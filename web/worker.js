// Keep both the solver and the simulation clock independent of browser rendering.
"use strict";

async function boot() {
  const indexURL = new URL("./runtime/", self.location.href).href;
  importScripts(indexURL + "pyodide.js");
  const python = await loadPyodide({ indexURL });
  const [response] = await Promise.all([fetch("./engine.zip"), python.loadPackage("numpy")]);
  if (!response.ok) throw new Error("The controller archive is unavailable.");
  python.unpackArchive(await response.arrayBuffer(), "zip");
  return python.runPython(`
import json
from tetris_ai.browser_session import Session

def handle(mode, seed, level, keys):
    global session
    if mode:
        session = Session(mode, seed, level)
        state = session.snapshot()
    else:
        state = session.advance(keys)
    return json.dumps(state, separators=(",", ":"))

handle
`);
}

let handle;
function failed(error) {
  console.error(error);
  postMessage({ type: "error", detail: String(error) });
}
boot().then(fn => {
  handle = fn;
  postMessage({ type: "ready" });
}).catch(failed);

onmessage = ({data}) => {
  const {id, mode = "", seed = 0, level = "", keys = 0} = data;
  try {
    postMessage({type: "frame", id, state: JSON.parse(handle(mode, seed, level, keys))});
  } catch (error) {
    failed(error);
  }
};
