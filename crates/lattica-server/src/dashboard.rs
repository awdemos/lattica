/// Static dark dashboard shell. Live data is fetched client-side from the
/// coordinator's JSON API.
pub fn html() -> &'static str {
    r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Lattica Coordinator</title>
<style>
:root { color-scheme: dark; }
body { margin: 0; background: #0d1117; color: #e6edf3; font: 15px/1.5 system-ui, sans-serif; }
header { padding: 1.2rem 2rem; border-bottom: 1px solid #21262d; display: flex; gap: 1rem; align-items: baseline; }
h1 { font-size: 1.2rem; margin: 0; }
main { padding: 1.5rem 2rem; display: grid; gap: 1.5rem; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); }
section { background: #161b22; border: 1px solid #21262d; border-radius: 8px; padding: 1rem 1.2rem; }
h2 { font-size: 0.95rem; text-transform: uppercase; letter-spacing: 0.05em; color: #7d8590; margin: 0 0 0.75rem; }
table { width: 100%; border-collapse: collapse; font-size: 0.9rem; }
th, td { text-align: left; padding: 0.3rem 0.5rem; border-bottom: 1px solid #21262d; }
code, .mono { font-family: ui-monospace, monospace; font-size: 0.85em; }
a { color: #58a6ff; }
.badge { display: inline-block; padding: 0.05rem 0.5rem; border-radius: 999px; background: #1f6feb33; font-size: 0.8em; }
</style>
</head>
<body>
<header>
<h1>Lattica Coordinator</h1>
<span class="badge">post-quantum distributed quantization</span>
</header>
<main>
<section>
<h2>Quick links</h2>
<ul>
<li><a href="/api/jobs">GET /api/jobs</a> list jobs</li>
<li><a href="/api/revocations">GET /api/revocations</a> revocation list</li>
<li><a href="/api/openapi.json">GET /api/openapi.json</a> OpenAPI document</li>
<li><a href="/metrics">GET /metrics</a> Prometheus text metrics</li>
<li><a href="/api/server-key">GET /api/server-key</a> server public keys</li>
</ul>
</section>
<section>
<h2>Jobs</h2>
<div id="jobs" class="mono">loading...</div>
</section>
<section>
<h2>Workers</h2>
<div id="workers" class="mono">loading...</div>
</section>
</main>
<script>
async function refresh() {
  try {
    const jobs = await (await fetch('/api/jobs')).json();
    document.getElementById('jobs').textContent = JSON.stringify(jobs, null, 2);
  } catch (e) { document.getElementById('jobs').textContent = 'unavailable'; }
}
refresh();
setInterval(refresh, 15000);
</script>
</body>
</html>
"#
}
