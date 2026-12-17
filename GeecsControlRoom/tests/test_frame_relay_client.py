"""Exercise the frame relay client with the relay's published header vocabulary under Node."""

import json
import runpy
from pathlib import Path

import pytest
from geecs_web_theme import static_dir

from tests._node import needs_node, run

_CONTRACT = (
    Path(__file__).resolve().parents[2]
    / "GeecsFrameRelay/geecs_frame_relay/contract.py"
)

_CLIENT = """
const fs = require("node:fs"), path = require("node:path");
const input = JSON.parse(fs.readFileSync(0, "utf8"));
global.window = global;
global.crypto = require("node:crypto").webcrypto;

require(process.argv[1]);
const fields = {
  Contract: input.version, Source: "CAM", Number: "42", Age: input.age,
  Form: "overview", Width: "1", Height: "1", Dtype: input.dtype, "Full-Scale": "4095",
  Sensor: "2,2", Origin: "0,0", Bin: "2", Token: "first"
};
const requests = [];
let frame = null;
global.fetch = async (url, init) => {
  requests.push([url.pathname, url.searchParams.get("viewer"), init.method || "GET"]);
  return {
    ok: true, status: 200, headers: {get(key) {
      if (!input.headers.includes(key)) throw new Error("Undeclared relay header: " + key);
      return fields[key.slice("X-Frame-".length)] ?? null;
    }},
    arrayBuffer: async () => Uint16Array.of(1234).buffer
  };
};
const setForm = GeecsFrameRelayClient("https://relay.test/frame/CAM", "CAM", 2, f => {
  frame = [f.number, f.data[0], GeecsFrameViewer.relayFrameAge(f, f.receivedAt + 2000)];
}, reason => {
  setForm(null);
  console.log(JSON.stringify({frame, reason, requests}));
}, "Test viewer");
setForm("overview");
"""


@needs_node
@pytest.mark.parametrize("age", ["1.25", None, "", "invalid"])
def test_relay_contract_and_elapsed_frame_age(age):
    contract = runpy.run_path(str(_CONTRACT))
    result = run(
        str(static_dir() / "frame_relay_client.js"),
        _CLIENT,
        json.dumps(
            dict(
                headers=contract["HEADERS"],
                version=contract["VERSION"],
                dtype=contract["DTYPE"],
                age=age,
            )
        ),
    )
    request, release = result["requests"]
    assert request == ["/frame/CAM", release[1], "GET"]
    assert release == ["/release", request[1], "POST"]
    assert request[1]
    if age == "1.25":
        assert result["frame"][:2] == ["42", 1234]
        assert result["frame"][2] == pytest.approx(3.25)
        assert result["reason"] == ""
    else:
        assert result["frame"] is None
        assert result["reason"] == "Invalid relay frame age"


@needs_node
def test_full_view_releases_and_resumes_only_for_visible_active_pages():
    result = run(
        str(static_dir() / "frame_relay_client.js"),
        """
global.window = global;
require(process.argv[1]);
const deviceView = GeecsFrameRelayClient.deviceView, calls = [], events = {};
global.document = {hidden: false, addEventListener: (type, fn) => events[type] = fn};
global.addEventListener = document.addEventListener;
let enabled = false, tag;
global.GeecsFrameRelayClient = (url, source, bin, receive, status, who) => {
  receive({number: "42"});
  return form => calls.push([form, who]);
};
const update = deviceView({dataset: {relayUrl: "https://relay.test/frame/CAM", relaySource: "CAM"}},
  "Loop display", () => enabled ? "full" : null, frame => tag = frame.tag, () => {});
enabled = true; update();
document.hidden = true; events.visibilitychange();
events.pagehide(); document.hidden = false; events.visibilitychange();
events.pageshow(); enabled = false; update();
console.log(JSON.stringify({calls, tag}));
""",
    )
    assert result["tag"] == "42"
    assert result["calls"] == [
        [form, "Loop display"]
        for form in [None, "full", None, None, None, "full", None]
    ]


@needs_node
@pytest.mark.parametrize("status", [403, 429, 503])
def test_device_page_can_distinguish_forbidden_form_from_capacity_refusal(status):
    result = run(
        str(static_dir() / "frame_relay_client.js"),
        """
global.window = global;
global.crypto = require("node:crypto").webcrypto;
require(process.argv[1]);
const status = Number(require("node:fs").readFileSync(0, "utf8"));
global.fetch = async () => ({
  ok: false, status, text: async () => "reason",
  json: async () => ({refused: "stream cap", holders: [{who: "another viewer"}]})
});
const select = GeecsFrameRelayClient("https://relay.test/frame/CAM", "CAM", 2,
  () => {}, (reason, code) => {
    select(null);
    console.log(JSON.stringify({reason, code}));
  }, "Camera page");
select("overview");
""",
        str(status),
    )
    assert result["code"] == status
    assert result["reason"] == (
        "stream cap · another viewer" if status == 429 else "reason"
    )
