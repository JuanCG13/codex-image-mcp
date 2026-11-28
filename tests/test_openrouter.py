import base64
import io
import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from codex_image_mcp import core, openrouter  # noqa: E402

KEY = "sk-or-test-not-a-real-key"
BG = (230, 30, 110)  # the "almost magenta" the model really returns


def sprite_png(bg=BG, size=64, noise=0) -> bytes:
    rng = np.random.default_rng(0)
    a = np.empty((size, size, 3), np.int16)
    a[:] = bg
    if noise:
        a += rng.integers(-noise, noise + 1, a.shape)
    a[24:40, 24:40] = (20, 60, 200)
    buf = io.BytesIO()
    Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), "RGB").save(buf, "PNG")
    return buf.getvalue()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append({"path": self.path, "body": body,
                                     "auth": self.headers.get("Authorization")})
        status, payload = self.server.reply(body)
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def echo_or_sprite(body):
    """Return the first reference image back (like a faithful edit), else a fresh sprite."""
    refs = body.get("input_references") or []
    if refs:
        png = base64.b64decode(refs[0]["image_url"]["url"].split(",", 1)[1])
    else:
        png = sprite_png(noise=12)
    return 200, {"data": [{"b64_json": base64.b64encode(png).decode(), "media_type": "image/png"}],
                 "usage": {"cost": 0.009}}


class OpenRouterTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.requests, self.server.reply = [], echo_or_sprite
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.saved = {k: os.environ.get(k) for k in (
            "OPENROUTER_API_KEY", "OPENROUTER_BASE_URL", "OPENROUTER_IMAGE_MODEL",
            "CODEX_IMAGE_OPENROUTER_DIR", "CODEX_IMAGE_PROVIDER", "CODEX_IMAGE_CONFIG")}
        os.environ.pop("OPENROUTER_IMAGE_MODEL", None)
        os.environ.pop("CODEX_IMAGE_PROVIDER", None)
        os.environ.update(OPENROUTER_API_KEY=KEY,
                          OPENROUTER_BASE_URL=f"http://127.0.0.1:{self.server.server_port}/api/v1",
                          CODEX_IMAGE_OPENROUTER_DIR=str(self.root / "raw"),
                          CODEX_IMAGE_CONFIG=str(self.root / "config.env"))

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        for k, v in self.saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.tmp.cleanup()

    def gen(self, name="out.png", **kw):
        kw.setdefault("provider", "openrouter")
        return core.generate("pixel robot", str(self.root / name), **kw)

    def test_generate_posts_to_images_api_and_reports_cost(self):
        ref = self.root / "ref.png"
        ref.write_bytes(sprite_png())
        result = self.gen(reference_images=[str(ref)], aspect_ratio="1:1", resolution="1K",
                          seed=7)
        (req,) = self.server.requests
        self.assertEqual(req["path"], "/api/v1/images")
        self.assertEqual(req["auth"], f"Bearer {KEY}")
        body = req["body"]
        self.assertEqual(body["model"], openrouter.DEFAULT_MODEL)
        self.assertEqual((body["aspect_ratio"], body["resolution"], body["seed"], body["n"]),
                         ("1:1", "1K", 7, 1))
        self.assertIn("pixel robot", body["prompt"])
        self.assertIn("references", body["prompt"])
        self.assertNotIn("built-in image generation tool", body["prompt"])
        self.assertTrue(body["input_references"][0]["image_url"]["url"]
                        .startswith("data:image/png;base64,"))
        self.assertEqual((result["provider"], result["model"], result["cost_usd"]),
                         ("openrouter", openrouter.DEFAULT_MODEL, 0.009))
        self.assertTrue(Path(result["raw_path"]).is_file())
        self.assertTrue(Path(result["raw_path"]).is_relative_to(self.root / "raw"))
        self.assertEqual((result["width"], result["height"]), (64, 64))
        self.assertNotIn(KEY, json.dumps(result))

    def test_model_comes_from_argument_then_env(self):
        os.environ["OPENROUTER_IMAGE_MODEL"] = "some/env-model"
        self.gen("a.png")
        self.gen("b.png", model="some/arg-model")
        self.assertEqual([r["body"]["model"] for r in self.server.requests],
                         ["some/env-model", "some/arg-model"])

    def test_optional_fields_are_left_out_when_unset(self):
        self.gen()
        body = self.server.requests[0]["body"]
        for name in ("aspect_ratio", "resolution", "seed", "input_references"):
            self.assertNotIn(name, body)

    def test_missing_key_is_a_clear_error_without_a_request(self):
        del os.environ["OPENROUTER_API_KEY"]
        with self.assertRaisesRegex(core.CodexImageError, "OPENROUTER_API_KEY"):
            self.gen()
        self.assertEqual(self.server.requests, [])
        self.assertFalse((self.root / "out.png").exists())

    def write_config(self, text):
        (self.root / "config.env").write_text(text)

    def test_key_model_and_provider_come_from_the_config_file(self):
        del os.environ["OPENROUTER_API_KEY"]
        self.write_config("# written by setup-openrouter.sh\n"
                          "OPENROUTER_API_KEY=sk-or-from-file\n"
                          "OPENROUTER_IMAGE_MODEL=some/file-model\n"
                          "CODEX_IMAGE_PROVIDER=openrouter\n")
        result = core.generate("pixel robot", str(self.root / "cfg.png"))
        (req,) = self.server.requests
        self.assertEqual(req["auth"], "Bearer sk-or-from-file")
        self.assertEqual(req["body"]["model"], "some/file-model")
        self.assertEqual(result["provider"], "openrouter")
        self.assertNotIn("sk-or-from-file", json.dumps(result))

    def test_environment_wins_over_the_config_file(self):
        self.write_config("OPENROUTER_API_KEY=sk-or-from-file\nCODEX_IMAGE_PROVIDER=codex\n")
        self.gen()
        self.assertEqual(self.server.requests[0]["auth"], f"Bearer {KEY}")

    def test_missing_key_error_points_to_the_setup_script(self):
        del os.environ["OPENROUTER_API_KEY"]
        with self.assertRaisesRegex(core.CodexImageError, "setup-openrouter.sh"):
            self.gen()

    def test_http_error_message_is_passed_on(self):
        self.server.reply = lambda body: (402, {"error": {"message": "Insufficient credits"}})
        with self.assertRaisesRegex(core.CodexImageError, "HTTP 402: Insufficient credits"):
            self.gen()
        self.assertFalse((self.root / "out.png").exists())

    def test_reply_without_image_is_an_error(self):
        self.server.reply = lambda body: (200, {"data": []})
        with self.assertRaisesRegex(core.CodexImageError, "no image"):
            self.gen()

    def test_unreachable_server_is_an_error(self):
        os.environ["OPENROUTER_BASE_URL"] = "http://127.0.0.1:9/api/v1"
        with self.assertRaisesRegex(core.CodexImageError, "could not reach OpenRouter"):
            self.gen()

    def test_too_many_references_are_refused(self):
        ref = self.root / "ref.png"
        ref.write_bytes(sprite_png())
        with self.assertRaisesRegex(core.CodexImageError, "at most 10"):
            self.gen(reference_images=[str(ref)] * 11)
        self.assertEqual(self.server.requests, [])

    def test_provider_env_and_validation(self):
        os.environ["CODEX_IMAGE_PROVIDER"] = "openrouter"
        result = core.generate("pixel robot", str(self.root / "env.png"))
        self.assertEqual(result["provider"], "openrouter")
        with self.assertRaisesRegex(core.CodexImageError, "provider must be one of"):
            self.gen("bad.png", provider="dalle")

    def test_auto_chroma_key_removes_a_drifted_noisy_background(self):
        result = self.gen(chroma_key="auto", tolerance=60, trim=True)
        with Image.open(result["path"]) as img:
            self.assertEqual(img.mode, "RGBA")
            self.assertEqual(img.size, (16, 16))
            a = np.asarray(img)
        self.assertTrue((a[..., 3] == 255).all())
        self.assertEqual(tuple(a[8, 8, :3]), (20, 60, 200))

    def test_exact_chroma_key_misses_the_drifted_background(self):
        result = self.gen(chroma_key="#FF00FF", tolerance=30, trim=True)
        with Image.open(result["path"]) as img:
            self.assertEqual(img.size, (64, 64))

    def test_bad_chroma_key_is_refused_before_any_request(self):
        with self.assertRaises(core.CodexImageError):
            self.gen(chroma_key="automatic")
        self.assertEqual(self.server.requests, [])

    def test_edit_sends_original_and_mask_with_a_direct_prompt(self):
        src = self.root / "src.png"
        img = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
        img.paste((200, 200, 200, 255), (8, 8, 24, 24))
        img.save(src)
        result = core.edit(str(src), "make it red", str(self.root / "edited.png"),
                           box=[8, 8, 16, 16], provider="openrouter", seed=3)
        (req,) = self.server.requests
        body = req["body"]
        self.assertEqual(len(body["input_references"]), 2)
        self.assertEqual(body["seed"], 3)
        self.assertIn("make it red", body["prompt"])
        self.assertIn("#FF00FF", body["prompt"])
        self.assertNotIn("DONE", body["prompt"])
        self.assertNotIn("shell", body["prompt"])
        self.assertEqual((result["provider"], result["cost_usd"]), ("openrouter", 0.009))
        self.assertLess(result["alignment"]["error"], 1)
        self.assertNotIn(KEY, json.dumps(result))

    def test_batch_passes_the_provider_to_every_job(self):
        jobs = [{"prompt": f"robot {i}", "output_path": str(self.root / f"r{i}.png")}
                for i in range(3)]
        results = core.generate_batch(jobs, 3, provider="openrouter", aspect_ratio="1:1")
        self.assertEqual([r["provider"] for r in results], ["openrouter"] * 3)
        self.assertEqual(len(self.server.requests), 3)
        self.assertTrue(all(r["body"]["aspect_ratio"] == "1:1" for r in self.server.requests))


if __name__ == "__main__":
    unittest.main()
