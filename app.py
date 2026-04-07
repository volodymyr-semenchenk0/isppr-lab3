import json

import numpy as np
from flask import Flask, request, Response

from discriminant import run_analysis, EXAMPLE_DATA, VARIANT3_DATA

app = Flask(__name__)


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.round(6).tolist()
        if isinstance(obj, (np.float64, np.float32)):
            return float(obj)
        return super().default(obj)


def to_json(data):
    return json.dumps(data, cls=NumpyEncoder, ensure_ascii=False)


EXAMPLE_RESULT = run_analysis(EXAMPLE_DATA["X"], EXAMPLE_DATA["Y"], EXAMPLE_DATA["Z"])
VARIANT3_RESULT = run_analysis(VARIANT3_DATA["X"], VARIANT3_DATA["Y"], VARIANT3_DATA["Z"])

PAGE_HTML = r"""<!DOCTYPE html>
<html lang="uk">
<head>
<meta charset="UTF-8">
<title>Дискримінантний аналіз — Лаб. 3</title>
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:'Segoe UI',Arial,sans-serif;background:#f0f2f5;color:#333}
.header{background:linear-gradient(135deg,#1e3a5f,#2c5f8a);color:#fff;padding:24px 32px;text-align:center}
.header h1{font-size:22px;margin-bottom:4px}
.header p{font-size:13px;opacity:.8}
.tabs{display:flex;justify-content:center;background:#1e3a5f;padding:0 16px}
.tab{padding:12px 28px;color:#aac;cursor:pointer;border-bottom:3px solid transparent;transition:.2s;font-size:14px}
.tab:hover{color:#fff}
.tab.active{color:#fff;border-bottom-color:#5ba3e6}
.container{max-width:960px;margin:24px auto;padding:0 16px}
.card{background:#fff;border-radius:8px;box-shadow:0 1px 4px rgba(0,0,0,.1);margin-bottom:16px;overflow:hidden}
.card-title{background:#e8edf5;padding:10px 16px;font-weight:600;font-size:14px;color:#1e3a5f;border-bottom:1px solid #d0d8e8}
.card-body{padding:16px}
table{width:100%;border-collapse:collapse;font-size:13px;margin:6px 0}
th{background:#1e3a5f;color:#fff;padding:6px 8px;text-align:center}
td{padding:5px 8px;text-align:center;border:1px solid #ddd}
tr:nth-child(even) td{background:#f4f6fb}
.result-box{display:inline-block;padding:10px 20px;border-radius:6px;font-weight:600;font-size:14px;margin:6px 8px}
.class-x{background:#d4edda;color:#155724;border:1px solid #c3e6cb}
.class-y{background:#f8d7da;color:#721c24;border:1px solid #f5c6cb}
.formula{background:#f8f9fa;padding:8px 12px;border-left:3px solid #5ba3e6;font-family:'Courier New',monospace;font-size:13px;margin:6px 0;word-break:break-all}
.tab-content{display:none}
.tab-content.active{display:block}
textarea{width:100%;font-family:monospace;font-size:13px;padding:8px;border:1px solid #ccc;border-radius:4px;margin:4px 0 8px}
label{font-size:13px;font-weight:600;margin-top:8px;display:block}
.btn{padding:10px 24px;background:#1e3a5f;color:#fff;border:none;border-radius:4px;cursor:pointer;font-size:14px;margin-top:8px}
.btn:hover{background:#2c5f8a}
.sl{font-size:13px;color:#666;margin:4px 0}
</style>
</head>
<body>
<div class="header">
  <h1>Дискримінантний аналіз</h1>
  <p>Лабораторна робота №3 — ІСППР, Семенченко В.М., варіант №3</p>
</div>
<div class="tabs" id="tabBar">
  <div class="tab active" data-tab="example">Приклад</div>
  <div class="tab" data-tab="variant">Варіант №3</div>
  <div class="tab" data-tab="custom">Довільні дані</div>
</div>
<div class="container">
  <div id="example" class="tab-content active"></div>
  <div id="variant" class="tab-content"></div>
  <div id="custom" class="tab-content">
    <div class="card">
      <div class="card-title">Введення даних</div>
      <div class="card-body">
        <label>Матриця X (рядки через «;», значення через «,»):</label>
        <textarea id="customX" rows="4">22.4,17.1,22; 224.2,17.1,23; 151.8,14.9,21.5; 147.3,13.6,28.7; 152.3,10.5,10.2</textarea>
        <label>Матриця Y:</label>
        <textarea id="customY" rows="4">46.8,4.4,11.1; 29,5.5,6.1; 52.1,4.2,11.8; 37.1,5.5,11.9; 64,4.2,12.9</textarea>
        <label>Z1, Z2 (рядки через «;»):</label>
        <textarea id="customZ" rows="2">75,9.6,18.5; 95,12.5,16.1</textarea>
        <button class="btn" id="btnCustom">Аналіз</button>
      </div>
    </div>
    <div id="customResults"></div>
  </div>
</div>

<script>
document.getElementById('tabBar').addEventListener('click', function(e) {
  var tab = e.target.closest('.tab');
  if (!tab) return;
  var id = tab.getAttribute('data-tab');
  document.querySelectorAll('.tab-content').forEach(function(t){t.classList.remove('active');});
  document.querySelectorAll('.tab').forEach(function(t){t.classList.remove('active');});
  document.getElementById(id).classList.add('active');
  tab.classList.add('active');
});

function matHTML(m, prec) {
  prec = prec || 4;
  var h = '<table>';
  for (var i = 0; i < m.length; i++) {
    h += '<tr>';
    for (var j = 0; j < m[i].length; j++) {
      var v = (typeof m[i][j] === 'number') ? m[i][j].toFixed(prec) : m[i][j];
      h += '<td>' + v + '</td>';
    }
    h += '</tr>';
  }
  return h + '</table>';
}

function fmt(arr, prec) {
  prec = prec || 4;
  return arr.map(function(v){ return (typeof v==='number') ? v.toFixed(prec) : v; }).join('; ');
}

function renderResults(data, cid) {
  var h = '';

  h += '<div class="card"><div class="card-title">Крок 1. Середні значення</div><div class="card-body">';
  h += '<div class="formula">X&#772; = [' + fmt(data.X_mean) + ']</div>';
  h += '<div class="formula">Y&#772; = [' + fmt(data.Y_mean) + ']</div>';
  h += '</div></div>';

  h += '<div class="card"><div class="card-title">Крок 2. Коваріаційні матриці Sx та Sy</div><div class="card-body">';
  h += '<p class="sl"><b>Sx:</b></p>' + matHTML(data.Sx);
  h += '<br><p class="sl"><b>Sy:</b></p>' + matHTML(data.Sy);
  h += '</div></div>';

  h += '<div class="card"><div class="card-title">Крок 3. Об\'єднана коваріаційна матриця S</div><div class="card-body">';
  h += '<p class="sl"><b>n1&middot;Sx:</b></p>' + matHTML(data.n1_Sx);
  h += '<br><p class="sl"><b>n2&middot;Sy:</b></p>' + matHTML(data.n2_Sy);
  h += '<br><p class="sl"><b>S:</b></p>' + matHTML(data.S);
  h += '</div></div>';

  h += '<div class="card"><div class="card-title">Крок 4. Зворотна матриця S&#x207B;&#xB9;</div><div class="card-body">';
  h += matHTML(data.S_inv, 6);
  h += '</div></div>';

  h += '<div class="card"><div class="card-title">Крок 5. Вектор коефіцієнтів A</div><div class="card-body">';
  h += '<div class="formula">X&#772; &minus; Y&#772; = [' + fmt(data.diff) + ']</div>';
  h += '<div class="formula">A = S&#x207B;&#xB9; &middot; (X&#772; &minus; Y&#772;) = [' + fmt(data.A) + ']</div>';
  h += '</div></div>';

  h += '<div class="card"><div class="card-title">Кроки 6&ndash;7. Оцінки дискримінантних функцій</div><div class="card-body">';
  h += '<div class="formula">Ux = [' + fmt(data.Ux) + ']</div>';
  h += '<div class="formula">Uy = [' + fmt(data.Uy) + ']</div>';
  h += '<div class="formula">&#362;x = ' + data.Ux_mean.toFixed(4) + ',&nbsp;&nbsp;&#362;y = ' + data.Uy_mean.toFixed(4) + '</div>';
  h += '</div></div>';

  h += '<div class="card"><div class="card-title">Крок 8. Дискримінантна константа</div><div class="card-body">';
  h += '<div class="formula">C = (&#362;x + &#362;y) / 2 = ' + data.C.toFixed(4) + '</div>';
  h += '</div></div>';

  h += '<div class="card"><div class="card-title">Результати класифікації</div><div class="card-body" style="text-align:center">';
  for (var i = 0; i < data.classifications.length; i++) {
    var c = data.classifications[i];
    var cls = (c['class'] === 'X') ? 'class-x' : 'class-y';
    h += '<div class="result-box ' + cls + '">' + c.name + ' = [' + c.Z.join('; ') + ']<br>';
    h += 'Uz = ' + c.Uz.toFixed(4) + ' &rarr; клас <b>' + c['class'] + '</b></div>';
  }
  h += '</div></div>';

  document.getElementById(cid).innerHTML = h;
}

function parseMatrix(text) {
  return text.split(';').map(function(r){ return r.trim().split(',').map(Number); });
}

document.getElementById('btnCustom').addEventListener('click', function() {
  var X = parseMatrix(document.getElementById('customX').value);
  var Y = parseMatrix(document.getElementById('customY').value);
  var Z = parseMatrix(document.getElementById('customZ').value);
  fetch('/api/analyze', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({X: X, Y: Y, Z: Z})
  }).then(function(r){ return r.json(); }).then(function(data){
    renderResults(data, 'customResults');
  });
});

// INJECTED_DATA_PLACEHOLDER
</script>
</body>
</html>"""


@app.route("/")
def index():
    inject = (
            "var exampleData = " + to_json(EXAMPLE_RESULT) + ";\n"
                                                             "var variantData = " + to_json(VARIANT3_RESULT) + ";\n"
                                                                                                               "renderResults(exampleData,  'example');\n"
                                                                                                               "renderResults(variantData, 'variant');\n"
    )
    html = PAGE_HTML.replace("// INJECTED_DATA_PLACEHOLDER", inject)
    return Response(html, mimetype="text/html; charset=utf-8")


@app.route("/api/analyze", methods=["POST"])
def analyze():
    data = request.json
    result = run_analysis(data["X"], data["Y"], data["Z"])
    return Response(to_json(result), mimetype="application/json; charset=utf-8")


if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5000)
