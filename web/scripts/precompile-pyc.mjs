// Build step for the browser edition: boot the backend once in Pyodide (Node) and compile every
// module it imports to unchecked-hash .pyc files. The browser unpacks them before importing, so it
// skips ~10 s of bytecode compilation on each visit. Same Pyodide version as the worker, so the
// bytecode matches the interpreter.
//
// usage: node scripts/precompile-pyc.mjs <backend.tar.gz> <out.tar.gz> <wheel>...

import fs from "node:fs";
import { loadPyodide } from "pyodide";

const config = JSON.parse(fs.readFileSync(new URL("../src/runtime/pyodide.config.json", import.meta.url), "utf8"));
const [backendPath, outPath, ...wheels] = process.argv.slice(2);
if (!backendPath || !outPath) {
  console.error("usage: node scripts/precompile-pyc.mjs <backend.tar.gz> <out.tar.gz> <wheel>...");
  process.exit(2);
}

// Node caches downloaded wheels on disk; keep them in the gitignored deploy cache.
const cacheDir = new URL("../../deploy/.cache/pyodide-packages/", import.meta.url).pathname;
const py = await loadPyodide({ packageBaseUrl: config.cdn, packageCacheDir: cacheDir });
await py.loadPackage(config.packages, { messageCallback: () => {} });
py.FS.mkdirTree("/app");
py.unpackArchive(new Uint8Array(fs.readFileSync(backendPath)), "gztar", { extractDir: "/app" });
wheels.forEach((w, i) => py.FS.writeFile(`/tmp/wheel_${i}.whl`, new Uint8Array(fs.readFileSync(w))));
py.globals.set("N_WHEELS", wheels.length);

try {
  const count = await py.runPythonAsync(`
import importlib.util, io, os, py_compile, site, sys, tarfile, warnings, zipfile
sp = site.getsitepackages()[0]
for i in range(N_WHEELS):
    zipfile.ZipFile(f"/tmp/wheel_{i}.whl").extractall(sp)
warnings.filterwarnings("ignore")
sys.path.insert(0, "/app")
os.chdir("/app")
from src.web_runtime.bridge import get_app
get_app()
import src.workspace  # noqa: F401  (pulls in the scoring stack)

files = sorted({
    m.__file__ for m in list(sys.modules.values())
    if getattr(m, "__file__", None) and m.__file__.endswith(".py")
    and (m.__file__.startswith(sp) or m.__file__.startswith("/app/"))
})
buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=9) as tar:
    for f in files:
        cfile = importlib.util.cache_from_source(f)
        py_compile.compile(f, cfile=cfile, doraise=True,
                           invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH)
        info = tar.gettarinfo(cfile, arcname=cfile.lstrip("/"))
        info.mtime = 0
        with open(cfile, "rb") as fh:
            tar.addfile(info, fh)
with open("/tmp/pyc.tar.gz", "wb") as fh:
    fh.write(buf.getvalue())
len(files)
`);
  fs.writeFileSync(outPath, py.FS.readFile("/tmp/pyc.tar.gz"));
  console.log(`precompiled ${count} modules -> ${outPath}`);
} catch (err) {
  console.error(String(err?.message || err).slice(-3000));
  process.exit(1);
}
