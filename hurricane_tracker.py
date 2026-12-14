#!/usr/bin/env python3
"""Hurricane Tracker — MATE ROV 2027 Ranger Task 2.3 (20 pts), fully offline.

Run:  python3 hurricane_tracker.py [port]      (port optional; default: free)
Opens http://127.0.0.1:<port>/ in the browser. No dependencies beyond stdlib
(numpy only needed at dev time by train.py; inference runs in the browser).

Tabs: Eye (sub-task 1) | Track (sub-task 2) | Forecast (sub-task 3, AI model).
Append ?selftest to the URL to run the built-in assertion suite.
Trained model weights are embedded between the MODEL_JSON markers by train.py.
"""
import json
import os
import re
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

PAGE = '''<!DOCTYPE html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Hurricane Tracker — Task 2.3</title>
<style>
:root{--bg:#0b1420;--panel:#12202f;--line:#22384f;--tx:#dce8f5;--dim:#8aa3bd;--acc:#4db1ff;--warn:#ffb020;--bad:#ff5d5d;--good:#3ddc84}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--tx);font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
header{display:flex;align-items:center;gap:14px;padding:10px 18px;background:var(--panel);border-bottom:1px solid var(--line)}
header h1{font-size:17px;margin:0;font-weight:650}
#clock{font:700 28px/1 ui-monospace,Menlo,monospace;color:var(--good)}
.timerrow{display:flex;gap:8px;align-items:center;margin-left:auto}
.timerrow .note{font-size:12px}
.tabs{display:flex;gap:6px}
.tabs button{background:transparent;border:1px solid var(--line);color:var(--dim);padding:7px 16px;border-radius:8px;font-size:15px;cursor:pointer}
.tabs button.on{background:var(--acc);color:#04121f;border-color:var(--acc);font-weight:700}
main{padding:14px 18px;max-width:1720px}
section{display:none}section.on{display:block}
.row{display:flex;gap:14px;flex-wrap:wrap;align-items:flex-start}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px}
button.act,input[type=file]{background:#1b3350;border:1px solid var(--line);color:var(--tx);padding:8px 13px;border-radius:8px;cursor:pointer;font-size:14px}
button.act:hover{border-color:var(--acc)}
button.mode{background:transparent;border:1px solid var(--line);color:var(--dim);padding:8px 13px;border-radius:8px;cursor:pointer;font-size:14px}
button.mode.on{background:var(--acc);color:#04121f;font-weight:700;border-color:var(--acc)}
canvas{background:#06101c;border:1px solid var(--line);border-radius:8px;max-width:100%;touch-action:none}
#eyeWrap{position:relative}
#loupe{position:absolute;right:10px;top:10px;border:2px solid var(--acc);border-radius:50%;pointer-events:none;background:#000;display:none}
table{border-collapse:collapse;width:100%;font-size:14px}
th,td{border:1px solid var(--line);padding:4px 7px;text-align:left}
td input{width:100%;background:#0b1826;border:1px solid transparent;color:var(--tx);padding:4px;border-radius:4px;font-size:14px}
td input:focus{border-color:var(--acc);outline:none}
.big{font:700 30px/1.3 ui-monospace,Menlo,monospace;color:var(--good)}
.mid{font:600 16px/1.5 ui-monospace,Menlo,monospace;color:var(--dim)}
.note{color:var(--dim);font-size:13px}
.warn{color:var(--warn)}.bad{color:var(--bad)}.good{color:var(--good)}
textarea{width:100%;background:#0b1826;color:var(--tx);border:1px solid var(--line);border-radius:8px;padding:10px;font:14px/1.5 ui-monospace,Menlo,monospace}
h3{margin:2px 0 8px;font-size:15px;color:var(--acc)}
.spacer{height:10px}
#status{margin-left:auto;font-size:13px;color:var(--dim)}
</style></head><body>
<header>
<h1>ROV Hurricane Tracker</h1>
<div class="tabs">
<button id="tabEye" class="on">1 · Eye</button>
<button id="tabTrack">2 · Track</button>
<button id="tabForecast">3 · Forecast (AI)</button>
</div>
<div class="timerrow"><span class="note">demo clock</span><b id="clock">15:00</b>
<button class="act" id="timerGo">Start</button><button class="act" id="timerRst">Reset</button></div>
<div id="status">offline · all data stays on this machine</div>
</header>
<main>

<!-- ============ TAB 1: EYE ============ -->
<section id="secEye" class="on">
<div class="row">
<div class="panel" style="flex:1 1 620px">
<h3>Load the judge's map</h3>
<div style="display:flex;gap:8px;flex-wrap:wrap">
<button class="act" id="eyeFileBtn">Choose file…</button>
<input type="file" id="eyeFile" accept="image/*" style="display:none">
<button class="act" id="eyeCamBtn">Webcam capture</button>
<span class="note" style="align-self:center">or drag an image here · or ⌘V paste · or screenshot</span>
</div>
<video id="cam" playsinline style="display:none;width:100%;border-radius:8px"></video>
<button class="act" id="camSnap" style="display:none">Capture frame</button>
<div class="spacer"></div>
<div id="eyeWrap"><canvas id="eyeCv" width="1000" height="640"></canvas>
<canvas id="loupe" width="170" height="170"></canvas></div>
<div style="display:flex;gap:8px;margin-top:8px;align-items:center;flex-wrap:wrap">
<button class="mode on" id="mCal">Calibrate grid</button>
<button class="mode" id="mEye">Mark eye</button>
<button class="act" id="eyeZoOut">−</button>
<button class="act" id="eyeZoIn">+</button>
<button class="act" id="viewRst">Reset view</button>
<span class="note" id="zoomLbl"></span>
<span class="note">wheel = zoom · drag = pan · click = action of selected mode</span>
</div>
</div>
<div class="panel" style="flex:1 1 380px;min-width:380px">
<h3>Grid calibration (click line crossings, type their labels)</h3>
<table id="calTbl"><thead><tr><th>#</th><th>Latitude label</th><th>Longitude label</th><th>resid</th><th></th></tr></thead><tbody></tbody></table>
<div class="note">Labels as printed, e.g. <b>18°N</b> / <b>153°W</b> or <b>18 28 N</b> / <b>153 11 W</b> or decimal. 3+ points needed; 4+ recommended. If only two labelled crossings are visible, click a third crossing (e.g. a grid line hitting the map border) and estimate its coordinates — the residual column will tell you if it fits.</div>
<div class="spacer"></div>
<h3>Eye position</h3>
<div id="eyeOut" class="big">—</div>
<div id="eyeOut2" class="mid">click “Mark eye”, then click the centre of the eye</div>
<div id="eyeSanity" class="note"></div>
<div class="spacer"></div>
<button class="act" id="lockBtn">Confirm &amp; lock answer</button>
<div class="note">One attempt only: two people must agree before locking, then read the DMS values to the judge.</div>
<div id="judgeRead" style="display:none;background:#000a14;border:2px solid var(--good);border-radius:12px;padding:26px;margin-top:12px;text-align:center">
<div style="font:64px/1.3 ui-monospace,Menlo,monospace;color:var(--good)" id="jdLat"></div>
<div style="font:64px/1.3 ui-monospace,Menlo,monospace;color:var(--good)" id="jdLon"></div>
<div style="font-size:22px;color:var(--dim);margin-top:4px">read these two numbers to the judge</div>
</div>
</div></div></section>

<!-- ============ TAB 2: TRACK ============ -->
<section id="secTrack">
<div class="row">
<div class="panel" style="flex:1 1 640px">
<h3>Track map</h3>
<canvas id="trkCv" width="1600" height="1000"></canvas>
<div style="display:flex;gap:8px;margin-top:8px;align-items:center;flex-wrap:wrap">
<button class="act" id="trkZoOut">−</button>
<button class="act" id="trkZoIn">+</button>
<button class="act" id="trkZoRst">Reset view</button>
<button class="act" id="pngTrack">Export track PNG</button>
<span class="note" id="trkNote">waiting for data…</span>
<span class="note">wheel = zoom · drag = pan</span>
</div>
</div>
<div class="panel" style="flex:1 1 420px;min-width:420px">
<h3>Data sheet (8 points)</h3>
<div style="display:flex;gap:8px;flex-wrap:wrap">
<button class="act" id="csvBtn">Import CSV…</button>
<input type="file" id="csvFile" accept=".csv,.txt,text/csv" style="display:none">
<button class="act" id="csvExBtn">Load manual example</button>
<button class="act" id="rowsClr">Clear</button>
</div>
<div class="note">USB-A drive not mounting? The printed sheet is your fallback — type it directly into the cells below.</div>
<div class="spacer"></div>
<table id="dataTbl"><thead><tr><th>Time</th><th>Latitude</th><th>Longitude</th><th>Wind km/h</th><th>Press mb</th><th>SST °C</th></tr></thead><tbody></tbody></table>
<div class="note">All cells editable — type the printed sheet if the CSV misparses. Lat/long accept DMS (30°13' N) or decimal.</div>
</div></div></section>

<!-- ============ TAB 3: FORECAST ============ -->
<section id="secForecast">
<div class="row">
<div class="panel" style="flex:1 1 640px">
<h3>AI graphic — model forecast overlay</h3>
<canvas id="fcCv" width="1600" height="1000"></canvas>
<div style="display:flex;gap:8px;margin-top:8px;flex-wrap:wrap;align-items:center">
<button class="act" id="fcRun">Run model</button>
<button class="act" id="fcZoOut">−</button>
<button class="act" id="fcZoIn">+</button>
<button class="act" id="fcZoRst">Reset view</button>
<button class="act" id="pngFc">Export AI graphic PNG</button>
<span class="note" id="fcNote"></span>
<span class="note">wheel = zoom · drag = pan</span>
</div>
</div>
<div class="panel" style="flex:1 1 460px;min-width:460px">
<h3>Prompt (auto-generated from the data)</h3>
<textarea id="promptBox" rows="18" spellcheck="false"></textarea>
<div style="display:flex;gap:8px;margin-top:8px">
<button class="act" id="copyPrompt">Copy prompt</button>
<span class="note">This prompt + the trained local model produced the graphic on the left.</span>
</div>
</div></div></section>

</main>
<pre id="selftest" style="display:none;padding:14px;font:13px/1.6 ui-monospace,monospace;white-space:pre-wrap"></pre>
<script>
"use strict";
// Trained expert model (MLP 42->32->8) — embedded by train.py. {} until trained.
// Optional eval-CSV injection for ?eval=<file> selftests (server fills the markers).
const EVAL_CSV = /*EVAL_CSV_START*/""/*EVAL_CSV_END*/;
const MODEL = /*MODEL_JSON_START*/
{"n_in":42,"hidden":32,"mu":[0.128931,-0.241892,1.270787,-0.448117,0.0,0.129981,-0.233426,1.156872,-0.406372,0.0,0.131675,-0.225727,1.02175,-0.373704,0.0,0.133657,-0.21745,0.895002,-0.325223,0.0,0.135845,-0.209775,0.728409,-0.281252,0.0,0.138214,-0.201111,0.577321,-0.227591,0.0,0.140743,-0.192288,0.397517,-0.180519,0.0,12.910519,16.99124,110.373983,983.017425,28.0,0.475745,-0.673435],"sd":[0.282018,0.439076,6.038445,2.526232,1.0,0.281966,0.412157,6.083247,2.535641,1.0,0.277328,0.408127,6.16072,2.571379,1.0,0.278767,0.405783,6.181278,2.588829,1.0,0.28365,0.41289,6.307094,2.636977,1.0,0.291014,0.422441,6.347603,2.657389,1.0,0.298752,0.434764,6.43831,2.691877,1.0,16.489184,108.769462,53.869786,22.81943,1.0,0.250467,1.287047],"omu":[0.143451,-0.182761,0.146376,-0.172648,0.149258,-0.162191,0.153166,-0.149398],"osd":[0.305945,0.447017,0.316991,0.465386,0.325978,0.475042,0.342693,0.508448],"W1":[0.103916,-0.018872,-0.037748,-0.046522,0.167509,0.02686,0.108039,0.072801,0.096171,0.126709,-0.214649,-0.218683,0.027277,-0.042038,-0.269473,0.084965,-0.08203,0.036739,0.09307,0.320667,-0.059173,-0.018336,-0.043783,-0.081536,-0.145129,0.100167,0.307287,0.06815,0.087705,0.403096,0.079457,-0.013134,0.014403,0.013407,-0.065212,0.168344,-0.072687,0.021111,-0.019567,-0.093815,0.065614,-0.103962,0.069382,0.026774,-0.045411,0.001323,-0.011664,0.079871,-0.133316,-0.01962,-0.031185,-0.072816,-0.140329,-0.033103,-0.016819,0.049705,-0.043086,0.127745,0.03618,0.081246,-0.05742,-0.00304,0.01653,0.031093,-0.012512,0.065923,-0.216209,0.023709,-0.372754,-0.016508,-0.027073,0.284718,0.082425,0.721611,-0.039807,0.004051,0.086592,0.101035,0.035468,-0.004386,0.06074,-0.257527,-0.111052,0.123552,0.002064,-0.216803,0.104944,0.144122,-0.08326,-0.093845,0.202533,0.078206,0.009305,0.532608,-0.106889,0.030095,-0.062843,-0.009536,-0.006913,0.102854,-0.418327,0.028457,0.080056,-0.04282,-0.059283,0.094648,-0.029719,-0.04038,0.46093,-0.057674,-0.016406,-0.003169,-0.008476,-0.041338,0.380322,0.130569,-0.034222,-0.053402,0.000232,-0.88758,-0.043789,-0.021018,-0.11917,0.063242,-0.033817,0.163455,0.017709,-0.063092,0.108863,0.0757,-0.093278,-0.25172,-0.005548,-0.07394,-0.010417,-0.172494,0.098818,-0.279552,0.120779,0.14856,-0.267458,-0.056651,0.005731,0.004082,-0.07897,0.017751,0.038049,-0.402653,-0.002767,0.030043,0.066066,0.136661,0.412145,0.11649,-0.007649,-0.29913,-0.217006,-0.110343,-0.291563,-0.144905,-0.101702,0.020579,0.074745,-0.001299,0.066654,-0.102775,-0.179911,-0.373678,0.112765,-0.182887,0.062833,0.001471,-0.575892,0.159949,-0.085105,-0.029566,-0.001709,0.069333,-0.219971,0.097925,-0.07516,-0.073128,0.058941,0.012881,-0.204689,0.029488,0.038736,0.300428,-0.20135,0.148255,-0.072511,-0.069855,-0.138072,0.108443,-0.174227,-0.069857,-0.019498,0.168216,-0.154849,0.269258,0.105888,0.027334,-0.082984,0.180929,-0.033241,0.053111,-0.027642,-0.05754,-0.049624,-0.029813,-0.137153,-0.00446,0.108037,0.129416,-0.030049,-0.120385,0.020985,0.019126,0.006136,-0.015488,0.094047,-0.317235,0.047517,-0.058557,0.162368,0.053331,-0.081027,-0.019585,0.095463,0.116859,0.17186,-0.040053,0.021425,-0.015054,0.227921,0.316499,-0.158242,0.033055,0.042743,-0.179895,-0.026973,0.443756,-0.053219,-0.062353,-0.278222,-0.244533,0.019085,0.006316,0.026391,-0.030261,-0.003847,0.193418,0.030789,-0.437488,0.118498,0.141484,0.306103,0.14073,-0.046961,-0.051441,-0.050389,-0.106959,-0.02669,0.152355,0.076788,0.059429,-0.358705,0.020607,0.03561,0.080593,-0.00682,0.141358,0.073504,0.189559,-0.094483,-0.00838,0.174823,-0.011123,-0.409359,-0.006763,-0.126596,-0.104634,-0.278413,0.184244,-0.236157,-0.122839,-0.111177,-0.04958,-0.157858,0.199719,0.134196,0.03872,0.263386,-0.006384,0.04462,-0.037353,-0.033202,0.01299,0.122304,-0.012453,0.01439,0.040881,0.090145,0.074503,0.4897,0.086783,0.107235,0.002818,0.646661,-0.008634,0.081238,0.101173,0.031758,-0.428906,0.09432,0.150333,-0.07767,0.009238,-0.07585,-0.333022,-0.015099,0.032902,-0.0833,0.151202,-0.390802,-0.545141,-0.053449,0.073588,-0.255617,0.111655,-0.112874,0.160068,-0.050767,-0.118674,0.153824,0.058498,-0.230974,0.102046,0.032285,-0.077386,0.266237,-0.27597,-0.088099,0.06525,0.14295,-0.161051,-0.313458,-0.242831,-0.076172,-0.119638,0.081626,0.269048,0.048481,-0.030759,0.02424,-0.207506,-0.243104,-0.149665,-0.050011,-0.047402,0.053862,0.243103,0.121367,0.042143,0.093725,0.039277,0.175969,0.537606,0.064752,-0.048704,0.04286,0.26839,0.031672,0.057165,0.024082,-0.390483,-0.026035,0.036922,0.024824,0.005952,0.06505,0.033799,0.315246,0.035728,0.057602,-0.058974,-0.003244,0.262246,-0.327866,-0.010331,0.105832,0.026313,-0.180234,0.403882,0.171162,-0.023824,-0.016125,0.053803,-0.058266,0.058799,-0.075779,-0.073649,0.353205,0.235049,0.034603,0.023219,0.067398,0.297854,0.300825,-0.382148,0.043282,-0.057978,0.015028,-0.140122,-0.076876,-0.348331,-0.37398,-0.016876,0.019157,0.114959,0.074001,0.290141,0.186261,0.202333,0.146562,-0.1413,-0.169314,-0.056029,0.009358,0.120049,0.109759,0.088023,-0.113918,-0.117047,0.300668,-0.238927,-0.178671,0.132848,0.163135,-0.244053,0.165427,-0.20021,0.097514,-0.04091,-0.374531,-0.073549,-0.06958,-0.028618,-0.059802,0.0561,0.132048,0.294813,-0.2861,-0.217576,-0.064784,-0.073313,-0.227683,0.268368,0.168676,-0.524133,-0.023509,-0.088772,0.065242,0.012678,-0.132789,-0.060711,-0.1279,0.024795,-0.119979,0.153532,-0.005347,-0.217913,-0.017924,0.170863,-0.199456,-0.02042,-0.127779,0.050422,-0.142729,0.047414,-0.11394,0.165709,0.018038,0.734512,-0.083246,0.062897,-0.128724,-0.670187,-0.196679,0.021102,-0.037626,0.343892,0.717278,-0.31537,-0.037949,-0.136754,0.005582,0.06854,0.137912,-0.007957,-0.008492,-0.470315,-0.183587,-0.093557,0.055217,0.156049,-0.164963,-0.123389,-0.220678,0.032747,0.203438,0.156795,0.131257,-0.081284,-0.074352,-0.082433,-0.146399,-0.121142,0.312227,0.024414,-0.080383,0.109211,0.053898,-0.115479,-0.188336,0.059975,-0.095901,-0.165253,-0.082898,-0.445251,-0.380362,-0.010227,0.112925,0.168921,0.516085,0.069263,-0.141963,-0.236792,-0.052204,0.215665,0.125884,0.146978,-0.115595,-0.080314,-0.079472,-0.097752,0.175323,0.148386,-0.002553,0.106653,-0.530391,-0.019775,0.272027,0.032008,-0.026464,0.035002,-0.0959,-0.06572,-0.06506,0.039442,-0.250416,-0.060003,-0.060988,0.015907,-0.070279,-0.053497,-0.016041,-0.011714,0.196134,0.053505,-0.047248,-0.025836,-0.278586,-0.229157,-0.09764,-0.20678,-0.090207,0.009931,-0.003128,0.02673,-0.175317,0.046415,-0.004901,-0.107412,-0.096749,0.066502,-0.011296,0.049496,0.022077,-0.023382,-0.024691,-0.014225,0.216949,-0.011911,0.102055,0.146648,0.067455,-0.20647,-0.048381,-0.077896,-0.176695,-0.053385,-0.076359,-0.02734,-0.069388,0.212506,0.155792,0.019337,0.205013,0.054128,-0.156124,-0.120258,-0.458954,0.361854,0.955331,0.205863,0.18488,0.07714,-0.488765,-0.867821,-0.193733,-0.136864,0.023887,-0.332955,0.046964,-0.074146,-0.147881,0.095782,-0.042763,-0.049203,0.057433,-0.096018,-0.049302,-0.091843,-0.030607,-0.038099,-0.127846,-0.022693,0.026391,0.083546,0.098542,-0.006088,-0.097272,-0.135182,0.34626,0.027338,-0.026675,-0.029789,0.063768,0.230025,-0.05658,0.116461,-0.04952,-0.061843,-0.098156,-0.354956,-0.012598,0.024889,0.079131,0.102652,0.038793,0.556042,0.071788,-0.018855,0.117608,0.120754,-0.006433,0.001967,0.013809,0.11654,-0.076946,-0.152037,0.047385,0.027957,-0.039388,-0.060996,0.204202,-0.087048,-0.011772,0.070409,-0.048676,0.148529,0.203889,0.042954,-0.041739,0.079802,0.005347,-0.029256,-0.101056,-0.317361,-0.043515,0.206573,-0.117275,0.218473,0.019723,-0.329722,0.102483,0.151581,0.115175,0.185992,-0.067634,0.087427,0.025705,-0.235414,-0.314476,0.000672,0.230493,-0.052646,0.032617,0.055118,-0.052448,-0.141603,0.024365,-0.0527,0.064844,0.112694,0.114145,0.129807,0.4764,0.266593,-0.096465,-0.025265,0.013211,-0.303712,0.004291,0.097981,-0.055925,-0.141539,-0.093726,-0.04792,-0.125558,0.201869,0.26715,0.48188,0.070152,-0.019188,0.003766,-0.134454,-0.043564,-0.425625,-0.116063,-0.226661,-0.103712,-0.114167,0.243925,0.040441,-0.096554,-0.16473,-0.189561,-0.225653,-0.39511,0.269905,0.175953,0.558437,0.046176,-0.069937,-0.208649,-0.494381,0.032134,0.085143,0.086621,-0.08883,0.226492,0.16717,0.110859,-0.048544,0.124807,0.292635,-0.090698,-0.060578,0.370696,-0.105076,-0.215538,0.121032,0.09093,-0.356916,0.036012,0.034886,0.102149,0.142871,-0.118957,0.316599,0.15899,-0.038062,-0.131781,-0.061265,-0.473959,-0.021122,-0.054832,0.140085,-0.000783,0.237781,0.034603,0.108593,0.063751,0.082806,0.144157,-0.014721,-0.034657,-0.009678,0.103474,0.076838,0.136429,-0.05785,-0.025694,-0.060353,0.01644,-0.147583,0.026549,0.044743,-0.046691,-0.05533,0.11929,-0.090853,-0.012021,0.093722,0.060623,-0.245416,0.028561,0.057623,-0.052942,-0.101221,-0.099155,0.176795,0.071641,-0.123318,-0.052524,-0.047899,0.101788,-0.077489,-0.002858,-0.026797,-0.228313,-0.071707,-0.030811,0.018881,-0.109241,0.162779,0.10143,0.01836,0.022371,0.011236,-0.095974,-0.060845,-0.056006,0.016192,0.082461,0.147063,0.029789,-0.111748,0.012217,-0.177619,-0.106086,-0.039357,-0.017199,-0.020452,0.050581,0.031275,0.001773,-0.093622,0.315893,0.189349,-0.067488,-0.093712,0.059776,0.02272,0.064934,0.024569,0.121407,-0.027838,-0.535051,-0.011041,0.029262,-0.092505,0.155016,-0.230145,0.049107,-0.072435,-0.126828,-0.385776,0.005333,-0.087419,-0.144737,0.033164,0.022504,-0.003593,0.007635,0.238146,0.110568,-0.127388,0.096855,-0.32598,0.022783,-0.341967,0.184115,-0.079574,-0.067281,-0.018293,0.476458,0.253021,0.073421,0.309343,0.119747,-0.372055,-0.04681,0.191386,-0.062339,-1.298076,-0.365311,-0.274946,0.145058,0.091109,1.06989,0.448336,0.361211,-0.056573,-0.230368,-0.054264,-0.011407,-0.108565,-0.015051,0.074492,-0.023856,-0.002315,-0.021593,-0.026259,-0.028238,-0.03264,0.416904,0.061229,0.038206,0.01345,-0.016482,0.098911,0.002853,0.028121,0.02817,0.004716,0.21485,-0.014133,0.004464,-0.004839,0.026667,0.148655,0.128782,-0.035096,0.018186,0.041279,0.444499,-0.030236,0.061329,-0.020446,0.009509,-0.069889,0.23897,0.06495,0.123188,0.10796,-0.0364,-0.04676,-0.002628,-0.058034,0.021432,0.349079,-0.027102,-0.001473,0.014542,-0.199549,0.222342,0.120145,0.25847,0.052141,0.074907,-0.078082,0.051999,-0.197716,0.297405,-0.327065,0.047291,-0.12008,-0.253265,-0.037296,-0.061562,0.102471,0.199455,-0.236164,-0.354489,0.355842,-0.171728,-0.311838,0.21579,-0.01615,0.275023,-0.145459,0.067925,-0.018509,-0.178839,-0.348341,-0.029335,-0.171706,-0.19829,0.088741,-0.012069,0.202731,0.016867,0.332812,0.094114,0.242396,-0.007986,-0.187435,-0.015823,0.018717,0.006252,0.023142,0.047661,0.100093,0.021897,0.014539,0.040997,-0.039562,-0.05356,-0.022674,0.489683,-0.0943,-0.03375,-0.019738,0.001788,-0.193398,0.25654,0.12323,0.010445,0.002091,-0.026696,0.25584,-0.030669,0.049069,0.02673,0.259426,-0.343976,-0.194233,0.00965,0.050463,0.043154,-0.101741,0.025306,-0.033969,-0.035211,-0.421304,0.04495,0.045152,0.037437,-0.21851,-0.14085,-0.098531,0.022564,-0.097442,0.114318,0.017666,-0.022489,0.631854,0.100571,0.013218,-0.135308,-0.096743,0.193871,0.197681,-0.160601,0.036596,-0.037521,0.458235,-0.08098,-0.038792,-0.069125,-0.119144,0.022969,0.007946,0.213222,-0.109611,0.014067,-0.036368,-0.206979,0.277722,-0.061567,-0.222728,-0.007862,0.488415,0.132293,0.090697,-0.138562,0.27556,-0.012895,-0.163018,0.011973,-0.047289,0.099323,0.077955,-0.108711,-0.037703,-0.000109,-0.05192,-0.013031,0.281298,-0.014652,-0.01109,0.101987,0.088497,0.364362,0.221003,0.065561,-0.024651,0.005794,0.110562,-0.052236,0.00964,0.007557,0.055092,-0.415475,-0.130306,0.005371,0.150857,0.038228,-0.128171,0.048472,-0.403586,-0.166554,-0.05906,0.194688,0.170198,-0.023202,-0.139363,-0.082878,-0.376021,-0.02601,0.038793,0.071068,-0.132936,0.039516,0.062118,-0.250581,0.048148,-0.015572,0.018683,0.009559,0.042245,-0.057389,-0.003205,0.009261,-0.04996,0.086681,-0.085272,0.059592,-0.112771,-0.032166,-0.231996,0.011691,-0.058013,0.114952,0.065471,-0.048591,-0.273401,-0.048011,-0.037012,-0.038151,0.130904,0.180706,-0.034122,0.153655,0.127571,0.108472,-0.021541,-0.125884,0.078471,0.082567,0.477737,0.046574,0.818887,-0.089197,-0.05107,-0.031329,-0.074335,0.21876,0.100915,-0.016416,-0.027102,-0.05603,0.161448,0.074796,-0.033022,0.09022,0.105209,-0.011095,-0.009391,-0.295914,-0.021327,-0.035331,-0.231004,0.164148,-0.054378,-0.002126,-0.021278,0.269888,-0.128094,-0.106126,-0.011415,-0.00486,-0.212913,0.017194,-0.058679,-0.003407,-0.058069,-0.097504,-0.175646,0.032101,-0.032686,0.075022,0.166208,-0.137293,-0.5712,-0.015504,-0.093947,-0.039879,-0.031504,0.041153,-0.019702,0.193425,0.093664,0.027415,0.31129,-0.092673,0.409183,-0.126043,-0.044598,-0.062939,0.001765,-0.006619,0.031435,-0.01941,0.202012,-0.114876,0.02983,0.079436,0.028872,-0.096287,-0.619212,0.37615,-0.206278,-0.054318,0.522504,0.906112,-1.050989,0.175281,0.096487,-0.248336,-0.061972,0.018316,0.039601,0.039066,-0.044193,0.079747,0.003508,0.086871,-0.028353,0.046475,0.053546,-0.150562,-0.075259,0.346138,0.021736,-0.010966,-0.198562,-0.083223,-0.015888,0.020184,0.086336,0.401573,0.036461,-0.425303,-0.136711,-0.061568,-0.171001,-0.169788,0.14818,0.136687,0.100646,0.427799,-0.713817,-0.76622,0.124059,-0.003554,0.171111,0.969246,0.720051,-0.09007,0.029423,0.194138,-0.144586,0.022792,0.131602,0.124291,0.075222,-0.006214,0.102308,-0.007496,0.532337,0.125039,0.116309,-0.202698,0.159185,-0.037437,0.021819,-0.011001,-0.139772,-0.171119,-0.302263,-0.08725,0.035591,-0.432385,-0.092071,0.301167,0.105762,0.043424,-0.04178,0.011548,-0.652714,0.171672,0.185191,0.075386,-0.279045,0.066318,-0.000454,-0.064046,-0.200459,-0.247309,-0.077239,0.027505,0.167226,0.216742,-0.322637,-0.068909,0.143357,0.295988,-0.05574,-0.216045,0.167095],"b1":[-0.468073,-0.09121,-0.826675,-0.552983,-0.97215,0.078633,0.052649,-0.199482,0.540566,0.355451,-0.016351,0.360966,-0.634766,0.035471,0.780584,-0.81066,0.037748,0.031581,-0.146218,-0.549472,0.180617,-0.075809,-0.263716,-0.372767,-0.347887,-0.410837,0.865371,0.104069,0.326251,-0.029488,-0.104949,-0.091941],"W2":[0.53571,0.348095,-0.319671,0.117419,-0.012297,0.138989,-0.148748,-0.088099,-0.164299,0.244473,0.252748,0.376881,-0.279201,-0.499896,-0.197678,-0.420437,0.462887,0.074565,-0.086698,0.778676,-0.15704,0.515928,0.466447,-0.194887,0.696953,0.427514,0.095218,-0.001563,-0.077728,0.28557,0.377582,0.075551,0.207739,0.242595,-0.046621,-0.330193,-0.596889,-0.293443,0.326008,-0.169694,-0.035599,0.445902,0.263712,0.128759,-0.22675,-0.05731,-0.484803,0.371796,0.14179,-0.247667,0.498221,0.153628,0.887788,0.053255,0.726421,0.117191,-0.96322,0.046817,-0.669498,-0.28993,-0.304858,-0.506009,0.358329,0.160771,0.665174,0.481537,-0.491269,-0.034342,0.340282,0.338559,-0.158918,-0.117123,-0.345531,0.25749,0.365856,0.273561,-0.457028,-0.666949,-0.358426,-0.636344,0.556564,-0.017761,-0.027232,0.564797,0.073699,0.592939,-0.14423,-0.272961,0.577335,0.470287,-0.072081,-0.232329,-0.210522,0.424027,0.352819,0.096381,0.295156,0.031552,0.040284,-0.351285,-1.01175,-0.671569,0.314702,-0.283548,-0.026401,0.604756,0.326309,0.211185,-0.404986,-0.079877,-0.494797,0.213704,0.114293,-0.257201,0.522208,0.112549,0.742956,0.117851,0.87726,0.32167,-0.567746,0.29539,-0.684571,-0.32505,-0.337359,-0.671224,0.44658,0.266128,0.732667,0.395234,-0.508733,-0.011331,-0.006489,0.303843,-0.297165,-0.234796,-0.471123,0.118772,0.11985,0.298727,-0.251682,-0.704008,-0.570533,-0.578432,0.317779,0.149676,0.088385,1.095762,0.309197,0.389732,-0.190341,-0.286403,0.41597,0.391357,0.331642,-0.046137,-0.105659,0.216133,0.40522,0.086451,0.406743,-0.051792,0.126892,-0.540632,-0.886405,-0.6829,0.475019,-0.306346,-0.010113,0.584057,0.512065,0.255825,-0.498245,-0.052669,-0.475474,0.128112,0.254184,-0.452506,0.499499,-0.115609,0.542228,0.26997,0.85655,0.288271,-0.365342,0.402093,-0.816238,-0.463462,-0.416968,-0.667725,0.311857,0.334495,0.666823,0.30381,-0.57016,-0.003637,-0.063714,0.175135,-0.382921,-0.252603,-0.428731,0.314991,0.111719,0.303935,-0.458812,-0.745606,-0.556592,-0.65057,0.243023,0.241314,0.123657,0.81373,0.153453,0.371085,-0.380277,-0.161635,0.67827,0.578017,0.013229,-0.255849,-0.267956,0.18299,0.556628,0.163214,0.52962,-0.095778,0.173342,-0.549078,-1.001632,-0.796913,0.369405,-0.354885,-0.026317,0.563963,0.500752,0.298523,-0.450619,-0.114478,-0.702711,0.043283,0.288488,-0.394853,0.492542,-0.037593,0.49317,0.355435,0.693542,0.298432,0.064933,0.362166,-0.803899,-0.536101,-0.524357,-0.759677,0.262924,0.339512],"b2":[0.521397,0.281718,0.491751,0.125847,0.427406,0.208833,0.4067,0.461864]}
/*MODEL_JSON_END*/;

const $ = id => document.getElementById(id);
const D2R = Math.PI/180;

/* demo countdown — the station gives 15:00; a visible clock keeps the run on pace */
let tLeft=900, timerInt=null;
function clockSet(t){ const s=$("clock");
  s.textContent=String(Math.floor(t/60)).padStart(2,"0")+":"+String(t%60).padStart(2,"0");
  s.style.color=t<60?"#ff5d5d":t<300?"#ffb020":"#3ddc84"; }
function timerStop(){ clearInterval(timerInt); timerInt=null; $("timerGo").textContent=tLeft?"Resume":"Start"; }
function timerStart(){ if(timerInt) return; timerInt=setInterval(()=>{ tLeft=Math.max(0,tLeft-1);
  clockSet(tLeft); if(!tLeft) timerStop(); },1000); $("timerGo").textContent="Pause"; }
$("timerGo").onclick=()=>timerInt?timerStop():timerStart();
$("timerRst").onclick=()=>{ timerStop(); tLeft=900; clockSet(tLeft); };
clockSet(tLeft);

/* browser-state persistence: a reload mid-demo must not cost the typed rows */
function saveState(){ try{ localStorage.setItem("ht_v1", JSON.stringify({
  cal:E.cal.map(c=>({x:c.x,y:c.y,lat:c.latEl.value,lon:c.lonEl.value})), eye:E.eye, rows:T.rows })); }catch(e){} }
function loadState(){ try{ const s=JSON.parse(localStorage.getItem("ht_v1")||"null");
  if(s&&Array.isArray(s.rows)&&s.rows.length===8){ T.rows=s.rows.map(r=>({time:r.time||"",lat:r.lat||"",
    lon:r.lon||"",wind:r.wind||"",pres:r.pres||"",sst:r.sst||""})); renderDataTbl(); } }catch(e){} }

/* ---------------- shared math ---------------- */
function parseDMS(s){
  if(s==null) return null;
  let u = String(s).trim().toUpperCase();
  if(!u) return null;
  let sign = 1;
  const hemi = u.match(/([NSEW])\\s*$/);
  if(hemi){ if(hemi[1]==='S'||hemi[1]==='W') sign=-1; u = u.slice(0,hemi.index); }
  const nums = u.match(/[-\\d.]+/g);
  if(!nums || !nums.length) return null;
  if(nums.length===1) return sign*parseFloat(nums[0]);
  if(nums.length===2) return sign*(parseFloat(nums[0])+parseFloat(nums[1])/60);
  return sign*(parseFloat(nums[0])+parseFloat(nums[1])/60+parseFloat(nums[2])/3600);
}
function fmtDMS(v){
  if(v==null||isNaN(v)) return "—";
  const hemi = v>=0 ? "N" : "S";
  let a = Math.abs(v);
  let tot = Math.round(a*3600);
  const d = Math.floor(tot/3600); tot-=d*3600;
  const m = Math.floor(tot/60); const s = tot-m*60;
  return d+"° "+String(m).padStart(2,"0")+"' "+String(s).padStart(2,"0")+'"';
}
function fmtDMSfull(v,isLat){
  if(v==null||isNaN(v)) return "—";
  return fmtDMS(v)+" "+(isLat?(v>=0?"N":"S"):(v>=0?"E":"W"));
}
function solve3(A,b){ // Gaussian elimination, 3x3
  const M=[[...A[0],b[0]],[...A[1],b[1]],[...A[2],b[2]]];
  for(let c=0;c<3;c++){
    let p=c; for(let r=c+1;r<3;r++) if(Math.abs(M[r][c])>Math.abs(M[p][c])) p=r;
    [M[c],M[p]]=[M[p],M[c]];
    if(Math.abs(M[c][c])<1e-12) return null;
    for(let r=0;r<3;r++){ if(r===c) continue; const f=M[r][c]/M[c][c];
      for(let k=c;k<4;k++) M[r][k]-=f*M[c][k]; }
  }
  return [M[0][3]/M[0][0],M[1][3]/M[1][1],M[2][3]/M[2][2]];
}
// affine fit: value = a0 + a1*x + a2*y  (least squares over cal points)
function fitAffine(pts,vals){
  const B=[0,0,0];
  const A=[[0,0,0],[0,0,0],[0,0,0]]; // normal equations for basis [1,x,y]
  pts.forEach((p,i)=>{ const v=[1,p.x,p.y];
    for(let a=0;a<3;a++){ for(let b=0;b<3;b++) A[a][b]+=v[a]*v[b]; B[a]+=v[a]*vals[i]; }
  });
  return solve3(A,B);
}
function catOf(w){ // Saffir-Simpson, lower-bound rule (manual table gaps are unreachable for integer km/h)
  if(w>=252) return 5; if(w>=209) return 4; if(w>=178) return 3;
  if(w>=154) return 2; if(w>=119) return 1; if(w>=62) return "TS"; return "TD";
}
const CATCOL = {5:"#8b0000",4:"#d11f25",3:"#e8720c",2:"#f0a500",1:"#f5d800",TS:"#3fae5a",TD:"#bfe8c8"};
const CATTXT = {5:"#fff",4:"#fff",3:"#fff",2:"#201500",1:"#201500",TS:"#03150a",TD:"#03150a"};
const KEYROWS = [[5,"> 252","> 156"],[4,"209 to 251","130 to 156"],[3,"178 to 208","111 to 129"],
  [2,"154 to 177","96 to 110"],[1,"119 to 153","74 to 95"],["TS","62 to 118","39 to 73"],["TD","< 61","< 38"]];
function parseTime(s){
  const m=String(s).match(/(\\d{1,2}):(\\d{2})\\s*([AP]M)?/i);
  if(!m) return null;
  let h=parseInt(m[1],10), mm=parseInt(m[2],10);
  if(m[3]){ const ap=m[3].toUpperCase();
    if(ap==="PM"&&h<12) h+=12;
    if(ap==="AM"&&h===12) h=0; }
  return h+mm/60; // bare HH:MM is treated as 24 h military time
}

/* ---------------- TAB 1: EYE ---------------- */
const E = {img:null,w:0,h:0,scale:1,ox:0,oy:0,cal:[],eye:null,locked:false,mode:"cal",fit:null};
const eyeCv = $("eyeCv"), elx = eyeCv.getContext("2d"), loupe = $("loupe"), lp = loupe.getContext("2d");

function geoQuality(){ // ratio of eigenvalues of click covariance; ~0 => near-collinear => fit unreliable
  const n=E.cal.length; if(n<3) return 0;
  let mx=0,my=0; E.cal.forEach(p=>{mx+=p.x;my+=p.y;}); mx/=n; my/=n;
  let sxx=0,syy=0,sxy=0;
  E.cal.forEach(p=>{sxx+=(p.x-mx)**2;syy+=(p.y-my)**2;sxy+=(p.x-mx)*(p.y-my);});
  sxx/=n;syy/=n;sxy/=n;
  const tr=sxx+syy, det=sxx*syy-sxy*sxy;
  if(!(tr>0)) return 0;
  const l1=(tr+Math.sqrt(Math.max(0,tr*tr-4*det)))/2, l2=(tr-Math.sqrt(Math.max(0,tr*tr-4*det)))/2;
  return Math.min(1,l2/Math.max(l1,1e-9));
}
function residText(i){ if(!E.resid||E.resid[i]==null) return "—";
  const r=E.resid[i];
  return '<span class="'+(r>5?"bad":r>2?"warn":"good")+'">'+r.toFixed(1)+"′</span>"; }
function updateResidCells(){ // refresh only the residual column; never rebuild inputs (kills focus while typing)
  const tb=$("calTbl").querySelector("tbody");
  [...tb.rows].forEach((tr,i)=>{ const td=tr.cells[3]; if(td) td.innerHTML=residText(i); });
}
function eyeFit(){ // recompute fit from input values, refresh residuals + readout without rebuilding the DOM
  const pts=[],lats=[],lons=[];
  E.cal.forEach(c=>{ const la=parseDMS(c.latEl.value), lo=parseDMS(c.lonEl.value);
    c.la=la; c.lo=lo;
    if(la!=null&&lo!=null){ pts.push({x:c.x,y:c.y}); lats.push(la); lons.push(lo); } });
  if(pts.length<3){ E.fit=null; E.degen=false; updateResidCells(); drawEye(); updEyeOut(); return; }
  E.degen = geoQuality() < 0.15; // nearly collinear clicks: fit is junk even with 0 residuals
  const fl=fitAffine(pts,lats), fo=fitAffine(pts,lons);
  E.fit=(fl&&fo&&!E.degen)?{lat:fl,lon:fo,n:pts.length}:null;
  E.resid = E.fit ? pts.map((p,i)=>{
    const la=E.fit.lat[0]+E.fit.lat[1]*p.x+E.fit.lat[2]*p.y;
    const lo=E.fit.lon[0]+E.fit.lon[1]*p.x+E.fit.lon[2]*p.y;
    return Math.hypot((la-lats[i])*60,(lo-lons[i])*60*Math.cos(lats[i]*D2R)); }) : null;
  updateResidCells(); drawEye(); updEyeOut(); saveState();
}
function pxToLL(x,y){ const f=E.fit; return {
  lat:f.lat[0]+f.lat[1]*x+f.lat[2]*y, lon:f.lon[0]+f.lon[1]*x+f.lon[2]*y }; }
function pxPerDeg(){ const f=E.fit; if(!f) return 0;
  return (Math.hypot(f.lon[1],f.lon[2])+Math.hypot(f.lat[1],f.lat[2]))/2*E.scale; }

function renderCalTable(){
  const tb=$("calTbl").querySelector("tbody"); tb.innerHTML="";
  E.cal.forEach((c,i)=>{
    const tr=document.createElement("tr");
    tr.innerHTML="<td>"+(i+1)+"</td>";
    const t1=document.createElement("td"), t2=document.createElement("td");
    c.latEl.style.width="100%"; c.lonEl.style.width="100%";
    t1.appendChild(c.latEl); t2.appendChild(c.lonEl); tr.append(t1,t2);
    const td=document.createElement("td"); td.innerHTML=residText(i);
    tr.appendChild(td);
    const tx=document.createElement("td"); const bx=document.createElement("button");
    bx.className="act"; bx.textContent="×"; bx.onclick=()=>{E.cal.splice(i,1);renderCalTable();eyeFit();};
    tx.appendChild(bx); tr.appendChild(tx); tb.appendChild(tr);
  });
}
function drawEye(){
  elx.fillStyle="#06101c"; elx.fillRect(0,0,eyeCv.width,eyeCv.height);
  if(!E.img){ elx.fillStyle="#8aa3bd"; elx.font="16px system-ui";
    elx.fillText("Load the map image (file / drag / paste / webcam)",30,40); return; }
  elx.save(); elx.translate(E.ox,E.oy); elx.scale(E.scale,E.scale);
  elx.imageSmoothingEnabled = E.scale<3;
  elx.drawImage(E.img,0,0);
  elx.restore();
  // markers
  E.cal.forEach((c,i)=>{ const x=c.x*E.scale+E.ox, y=c.y*E.scale+E.oy;
    elx.strokeStyle="#4db1ff"; elx.lineWidth=2;
    elx.strokeRect(x-7,y-7,14,14);
    elx.fillStyle="#4db1ff"; elx.font="bold 14px system-ui"; elx.fillText(String(i+1),x+10,y-8); });
  if(E.eye){ const x=E.eye.x*E.scale+E.ox, y=E.eye.y*E.scale+E.oy;
    elx.strokeStyle=E.locked?"#3ddc84":"#ff5d5d"; elx.lineWidth=2;
    elx.beginPath(); elx.arc(x,y,10,0,7); elx.moveTo(x-18,y); elx.lineTo(x+18,y);
    elx.moveTo(x,y-18); elx.lineTo(x,y+18); elx.stroke();
    if(E.fit&&!E.degen){ // 5 arcmin tolerance zone, scaled to the current zoom
      const r5=pxPerDeg()*5/60;
      elx.setLineDash([6,5]); elx.strokeStyle="rgba(255,150,0,.95)"; elx.lineWidth=2;
      elx.beginPath(); elx.arc(x,y,r5,0,7); elx.stroke(); elx.setLineDash([]);
      elx.fillStyle="#ff9500"; elx.font="bold 13px system-ui";
      elx.fillText("5′ zone",x+r5+8,y-10); } }
  const zl=$("zoomLbl"); if(zl) zl.textContent=Math.round(E.scale*100)+"%";
}
function updEyeOut(){
  if(E.degen){ $("eyeOut").textContent="—";
    $("eyeOut2").innerHTML='<span class="bad">calibration unreliable: clicks are nearly on one line — add a crossing off the diagonal</span>';
    $("eyeSanity").textContent=""; return; }
  if(!E.fit){ $("eyeOut").textContent="—"; $("eyeOut2").textContent="need 3+ valid calibration points"; $("eyeSanity").textContent=""; return; }
  if(!E.eye){ $("eyeOut").textContent="—"; return; }
  const ll=pxToLL(E.eye.x,E.eye.y);
  $("eyeOut").textContent = fmtDMSfull(ll.lat,true)+"   "+fmtDMSfull(ll.lon,false);
  $("eyeOut2").textContent = "decimal: "+ll.lat.toFixed(4)+", "+ll.lon.toFixed(4);
  const worst=E.resid?Math.max(...E.resid):0;
  $("eyeSanity").innerHTML = "fit points: "+E.fit.n+" · worst residual "+worst.toFixed(1)+"′ "+
    (worst>5?'<span class="bad">(reclick those crossings)</span>':'<span class="good">(within 5′ tolerance)</span>');
}
function screenToImg(ev){ const r=eyeCv.getBoundingClientRect();
  const sx=(ev.clientX-r.left)*(eyeCv.width/r.width), sy=(ev.clientY-r.top)*(eyeCv.height/r.height);
  return {x:(sx-E.ox)/E.scale, y:(sy-E.oy)/E.scale}; }

let drag=null;
eyeCv.addEventListener("mousedown",ev=>{ drag={x:ev.clientX,y:ev.clientY,ox:E.ox,oy:E.oy,moved:false}; });
window.addEventListener("mousemove",ev=>{
  if(drag){ if(Math.hypot(ev.clientX-drag.x,ev.clientY-drag.y)>4) drag.moved=true;
    if(drag.moved){ const r=eyeCv.getBoundingClientRect();
      E.ox=drag.ox+(ev.clientX-drag.x)*(eyeCv.width/r.width);
      E.oy=drag.oy+(ev.clientY-drag.y)*(eyeCv.height/r.height); drawEye(); } }
  drawLoupe(ev);
});
window.addEventListener("mouseup",ev=>{
  if(!drag) return; const wasDrag=drag.moved; drag=null;
  if(wasDrag||E.locked) return;
  const r=eyeCv.getBoundingClientRect();
  if(ev.clientX<r.left||ev.clientX>r.right||ev.clientY<r.top||ev.clientY>r.bottom) return;
  const p=screenToImg(ev);
  if(!E.img||p.x<0||p.y<0||p.x>E.w||p.y>E.h) return;
  if(E.mode==="cal"){ const latEl=document.createElement("input"), lonEl=document.createElement("input");
    latEl.placeholder="e.g. 18 N"; lonEl.placeholder="e.g. 153 W";
    latEl.addEventListener("input",eyeFit); lonEl.addEventListener("input",eyeFit);
    E.cal.push({x:p.x,y:p.y,latEl,lonEl}); renderCalTable(); eyeFit(); }
  else { E.eye=p; updEyeOut(); drawEye(); saveState(); }
});
eyeCv.addEventListener("wheel",ev=>{
  ev.preventDefault(); if(!E.img) return;
  const p=screenToImg(ev), k=ev.deltaY<0?1.25:0.8;
  const r=eyeCv.getBoundingClientRect();
  const sx=(ev.clientX-r.left)*(eyeCv.width/r.width), sy=(ev.clientY-r.top)*(eyeCv.height/r.height);
  E.scale=Math.min(40,Math.max(0.2,E.scale*k));
  E.ox=sx-p.x*E.scale; E.oy=sy-p.y*E.scale; drawEye();
},{passive:false});
function drawLoupe(ev){
  if(!E.img||!$("secEye").classList.contains("on")) return;
  const r=eyeCv.getBoundingClientRect();
  const outside=ev.clientX<r.left||ev.clientX>r.right||ev.clientY<r.top||ev.clientY>r.bottom;
  loupe.style.display=outside?"none":"block";
  if(!E.img||outside) return;
  const sx=(ev.clientX-r.left)*(eyeCv.width/r.width), sy=(ev.clientY-r.top)*(eyeCv.height/r.height);
  lp.fillStyle="#000"; lp.fillRect(0,0,170,170);
  const L=8, hw=170/L/2;  // fixed 8x magnification of the raw image around the cursor, any view zoom
  lp.drawImage(E.img, sx/E.scale-hw, sy/E.scale-hw, hw*2, hw*2, 0,0,170,170);
  lp.strokeStyle="#ff5d5d"; lp.lineWidth=2; lp.beginPath(); lp.moveTo(85,73); lp.lineTo(85,97);
  lp.moveTo(73,85); lp.lineTo(97,85); lp.stroke();
  lp.strokeStyle="rgba(255,93,93,.7)"; lp.lineWidth=2.5; lp.beginPath(); lp.arc(85,85,81,0,7); lp.stroke();
}
function loadEyeImage(src){
  const im=new Image();
  im.onload=()=>{ E.img=im; E.w=im.width; E.h=im.height; E.cal=[]; E.eye=null; E.locked=false; E.fit=null;
    const k=Math.min(eyeCv.width/im.width,eyeCv.height/im.height)*0.98;
    E.scale=k; E.ox=(eyeCv.width-im.width*k)/2; E.oy=(eyeCv.height-im.height*k)/2;
    loupe.style.display="block";
    renderCalTable(); drawEye(); updEyeOut(); };
  im.src=src;
}
$("eyeFileBtn").onclick=()=>$("eyeFile").click();
$("eyeFile").onchange=ev=>{ const f=ev.target.files[0]; if(f) loadEyeImage(URL.createObjectURL(f)); };
const eyeWrap=$("eyeWrap");
eyeWrap.addEventListener("dragover",ev=>ev.preventDefault());
eyeWrap.addEventListener("drop",ev=>{ ev.preventDefault(); const f=ev.dataTransfer.files[0];
  if(f&&f.type.startsWith("image/")) loadEyeImage(URL.createObjectURL(f)); });
window.addEventListener("paste",ev=>{
  if(!$("secEye").classList.contains("on")) return;
  for(const it of ev.clipboardData.items) if(it.type.startsWith("image/")){
    const rd=new FileReader(); rd.onload=()=>loadEyeImage(rd.result); rd.readAsDataURL(it.getAsFile()); return; }
});
$("mCal").onclick=()=>{E.mode="cal";$("mCal").classList.add("on");$("mEye").classList.remove("on");};
$("mEye").onclick=()=>{E.mode="eye";$("mEye").classList.add("on");$("mCal").classList.remove("on");};
$("lockBtn").onclick=()=>{ if(!E.fit||!E.eye) return; E.locked=true;
  $("lockBtn").textContent="Locked ✓ (one attempt — read it to the judge)"; drawEye(); saveState();
  const ll=pxToLL(E.eye.x,E.eye.y);
  $("jdLat").textContent=fmtDMSfull(ll.lat,true); $("jdLon").textContent=fmtDMSfull(ll.lon,false);
  $("judgeRead").style.display="block"; };
$("viewRst").onclick=()=>{ if(!E.img) return; E.scale=Math.min(eyeCv.width/E.w,eyeCv.height/E.h)*0.98;
  E.ox=(eyeCv.width-E.w*E.scale)/2; E.oy=(eyeCv.height-E.h*E.scale)/2; drawEye(); };
function eyeZoom(k){ if(!E.img) return; const u=eyeCv.width/2, v=eyeCv.height/2;
  const ixp=(u-E.ox)/E.scale, iyp=(v-E.oy)/E.scale;
  E.scale=Math.min(40,Math.max(0.2,E.scale*k));
  E.ox=u-ixp*E.scale; E.oy=v-iyp*E.scale; drawEye(); }
$("eyeZoIn").onclick=()=>eyeZoom(1.35); $("eyeZoOut").onclick=()=>eyeZoom(1/1.35);
$("eyeCamBtn").onclick=async()=>{
  try{ const st=await navigator.mediaDevices.getUserMedia({video:{width:1920,height:1080}});
    const v=$("cam"); v.srcObject=st; v.style.display="block"; $("camSnap").style.display="inline-block";
    $("camSnap").onclick=()=>{ const c=document.createElement("canvas"); c.width=v.videoWidth; c.height=v.videoHeight;
      c.getContext("2d").drawImage(v,0,0); loadEyeImage(c.toDataURL("image/png"));
      st.getTracks().forEach(t=>t.stop()); v.style.display="none"; $("camSnap").style.display="none"; };
  }catch(e){ alert("Webcam unavailable: "+e.message); }
};

/* ---------------- TAB 2: TRACK ---------------- */
const EXAMPLE_CSV = `Time,Latitude,Longitude,Wind Speed,Pressure,Sea Surface Temperature
10:00 AM,30°13' N,76°35' W,141 km/h,993 mb,29.3 C
12:00 PM,30°50' N,77°00' W,160 km/h,975 mb,29.8 C
2:00 PM,31°45' N,77°18' W,163 km/h,968 mb,29.4 C
4:00 PM,32°20' N,77°12' W,194 km/h,948 mb,29.9 C
6:00 PM,32°51' N,76°51' W,202 km/h,952 mb,30.2 C
8:00 PM,33°21' N,76°00' W,170 km/h,971 mb,31.0 C
10:00 PM,33°34' N,75°34' W,148 km/h,984 mb,30.4 C
12:00 AM,33°39' N,74°54' W,131 km/h,990 mb,29.7 C`;

const T = {rows:[]};
function blankRows(n){ const r=[]; for(let i=0;i<n;i++) r.push({time:"",lat:"",lon:"",wind:"",pres:"",sst:""}); return r; }
function parseCSV(text){
  if(text.charCodeAt(0)===0xFEFF) text=text.slice(1);  // strip UTF-8 BOM (Excel export)
  const lines=text.split(/\\r?\\n/).filter(l=>l.trim());
  let hi=-1,map=null;
  for(let i=0;i<Math.min(10,lines.length);i++){
    const cells=lines[i].split(/[,;\\t]/).map(s=>s.trim().toUpperCase());
    const idx={};
    cells.forEach((c,j)=>{ if(/TIME/.test(c)) idx.time=j; else if(/LAT/.test(c)) idx.lat=j;
      else if(/LON/.test(c)&&!/ALON/.test(c)) idx.lon=j;
      else if(/WIND|WS\\b|VMAX|VMAX/.test(c)) idx.wind=j;
      else if(/PRESS|MSLP|SLP/.test(c)) idx.pres=j;
      else if(/SST|SEA SURFACE|TEMP/.test(c)) idx.sst=j; });
    if(idx.time!=null&&idx.lat!=null&&idx.lon!=null){ hi=i; map=idx; break; }
  }
  if(!map) return null;
  const rows=[];
  for(let i=hi+1;i<lines.length&&rows.length<8;i++){
    const c=lines[i].split(/[,;\\t]/);
    if(c.length<3) continue;
    rows.push({time:(c[map.time]||"").trim(),lat:(c[map.lat]||"").trim(),lon:(c[map.lon]||"").trim(),
      wind:map.wind!=null?(c[map.wind]||"").trim():"",pres:map.pres!=null?(c[map.pres]||"").trim():"",
      sst:map.sst!=null?(c[map.sst]||"").trim():""});
  }
  return rows.length>=2?rows:null;
}
function num(s){ const m=String(s).match(/-?\\d+(\\.\\d+)?/); return m?parseFloat(m[0]):NaN; }
function cleanRows(){ // -> analysis form
  const out=T.rows.map(r=>({time:r.time,lat:parseDMS(r.lat),lon:parseDMS(r.lon),
    wind:num(r.wind),pres:num(r.pres),sst:num(r.sst),h:parseTime(r.time)}));
  const good=out.filter(r=>r.lat!=null&&r.lon!=null&&!isNaN(r.wind));
  // unwrap times (12:00 AM after 10 PM => next day)
  let prev=null; good.forEach(r=>{ if(r.h==null) r.h=good.indexOf(r)*2;
    if(prev!=null&&r.h<prev) r.h+=24; prev=r.h; });
  return good;
}
function cadence(g){ const d=[]; for(let i=1;i<g.length;i++) d.push(g[i].h-g[i-1].h);
  d.sort((a,b)=>a-b); return d.length?d[Math.floor(d.length/2)]:2; }

function renderDataTbl(){
  const tb=$("dataTbl").querySelector("tbody"); tb.innerHTML="";
  T.rows.forEach((r,i)=>{
    const tr=document.createElement("tr");
    ["time","lat","lon","wind","pres","sst"].forEach(k=>{
      const td=document.createElement("td"), inp=document.createElement("input");
      inp.value=r[k]; inp.placeholder=k==="lat"?"30°13' N":k==="lon"?"76°35' W":"";
      inp.oninput=()=>{ r[k]=inp.value; redrawTrack(); saveState(); };
      td.appendChild(inp); tr.appendChild(td); });
    tb.appendChild(tr);
  });
  redrawTrack();
}
function setRows(rows){ T.rows=rows; renderDataTbl(); saveState(); }

function drawMap(ctx,W,H,g,opts){
  const fcast=opts.forecast||[];
  ctx.fillStyle="#0a1a2c"; ctx.fillRect(0,0,W,H);
  const all=[...g,...fcast.map(p=>({lat:p.lat,lon:p.lon}))];
  if(!all.length){ ctx.fillStyle="#8aa3bd"; ctx.font="22px system-ui";
    ctx.fillText("import the 8 data points first",40,60); return; }
  let la0=Math.min(...all.map(p=>p.lat)), la1=Math.max(...all.map(p=>p.lat));
  let lo0=Math.min(...all.map(p=>p.lon)), lo1=Math.max(...all.map(p=>p.lon));
  const padLa=Math.max(1.5,(la1-la0)*0.25), padLo=Math.max(1.5,(lo1-lo0)*0.25);
  la0-=padLa; la1+=padLa; lo0-=padLo; lo1+=padLo;
  const keyW=opts.key===false?0:360, m=30;
  const sc=Math.min((W-keyW-m*2)/(lo1-lo0),(H-m*2)/(la1-la0));
  const ox=(W-keyW)/2-(lo0+lo1)/2*sc, oy=H/2+(la0+la1)/2*sc;
  const X=lo=>ox+lo*sc, Y=la=>oy-la*sc;
  // sea tint (device space so a panned view never shows a seam)
  const gr=ctx.createLinearGradient(0,0,0,H); gr.addColorStop(0,"#0d2438"); gr.addColorStop(1,"#071726");
  ctx.fillStyle=gr; ctx.fillRect(0,0,W,H);
  // user pan/zoom (wheel + drag + buttons), keyed by canvas
  const V=VIEWS[opts.cs];
  if(V&&(V.z!==1||V.x||V.y)){ ctx.save(); ctx.translate(V.x,V.y); ctx.scale(V.z,V.z); }
  // graticule every 1 degree
  ctx.lineWidth=1.4; ctx.strokeStyle="rgba(190,220,255,.35)"; ctx.font="20px system-ui"; ctx.fillStyle="rgba(190,220,255,.75)";
  for(let lo=Math.ceil(lo0);lo<=lo1;lo++){ ctx.beginPath(); ctx.moveTo(X(lo),0); ctx.lineTo(X(lo),H); ctx.stroke();
    ctx.fillText(Math.abs(lo)+"°"+(lo<0?"W":"E"),X(lo)+5,H-12); }
  for(let la=Math.ceil(la0);la<=la1;la++){ ctx.beginPath(); ctx.moveTo(0,Y(la)); ctx.lineTo(W-keyW,Y(la)); ctx.stroke();
    ctx.fillText(Math.abs(la)+"°"+(la<0?"S":"N"),10,Y(la)-6); }
  // track line
  if(g.length>1){ ctx.lineWidth=5; ctx.strokeStyle="#9fd8ff"; ctx.beginPath();
    g.forEach((r,i)=>i?ctx.lineTo(X(r.lon),Y(r.lat)):ctx.moveTo(X(r.lon),Y(r.lat))); ctx.stroke(); }
  // forecast dashed
  if(fcast.length){ const last=g[g.length-1];
    // uncertainty cone: fan from the last observed point, widening per step
    ctx.fillStyle="rgba(255,218,80,.14)";
    ctx.beginPath(); ctx.moveTo(X(last.lon),Y(last.lat));
    for(let k=fcast.length-1;k>=0;k--){
      const p=fcast[k], w=0.25*(k+1)*sc; // cone half-width in px, widens with horizon
      ctx.lineTo(X(p.lon)+w,Y(p.lat));
    }
    for(let k=0;k<fcast.length;k++){
      const p=fcast[k], w=0.25*(k+1)*sc;
      ctx.lineTo(X(p.lon)-w,Y(p.lat));
    }
    ctx.closePath(); ctx.fill();
    // dashed median line
    ctx.setLineDash([14,10]); ctx.lineWidth=5; ctx.strokeStyle="#ffd43b"; ctx.beginPath();
    ctx.moveTo(X(last.lon),Y(last.lat));
    fcast.forEach(p=>ctx.lineTo(X(p.lon),Y(p.lat))); ctx.stroke(); ctx.setLineDash([]);
    // forecast diamonds + labels
    ctx.font="bold 20px system-ui";
    fcast.forEach((p,i)=>{ const x=X(p.lon),y=Y(p.lat);
      ctx.fillStyle="#ffd43b"; ctx.beginPath(); ctx.moveTo(x,y-13); ctx.lineTo(x+13,y); ctx.lineTo(x,y+13); ctx.lineTo(x-13,y); ctx.closePath(); ctx.fill();
      ctx.fillStyle="#04121f"; ctx.fillText("F"+(i+1),x-9,y+7);
      ctx.fillStyle="#ffe98a"; ctx.fillText(fmtDMSfull(p.lat,true)+" "+fmtDMSfull(p.lon,false),x+18,y-14); }); }
  // points: time + wind alongside + category
  g.forEach((r,i)=>{ const x=X(r.lon),y=Y(r.lat),c=catOf(r.wind);
    ctx.beginPath(); ctx.arc(x,y,15,0,7); ctx.fillStyle=CATCOL[c]; ctx.fill();
    ctx.lineWidth=3; ctx.strokeStyle="#fff"; ctx.stroke();
    ctx.fillStyle="#fff"; ctx.font="bold 15px system-ui"; ctx.textAlign="center";
    ctx.fillText(String(c),x,y+5); ctx.textAlign="left";
    const lab=(r.time?r.time+"  ":"")+Math.round(r.wind)+" km/h";
    ctx.font="bold 21px system-ui";
    const wdt=ctx.measureText(lab).width+14;
    ctx.fillStyle="rgba(4,18,31,.85)"; ctx.fillRect(x+20,y-30,wdt,30);
    ctx.strokeStyle="rgba(190,220,255,.5)"; ctx.lineWidth=1; ctx.strokeRect(x+20,y-30,wdt,30);
    ctx.fillStyle="#eaf4ff"; ctx.fillText(lab,x+27,y-8); });
  // Saffir-Simpson key
  if(opts.key!==false){ const kx=W-keyW+20, ky=60;
    ctx.fillStyle="rgba(6,16,28,.92)"; ctx.fillRect(kx-14,ky-56,keyW-24,560);
    ctx.strokeStyle="#22384f"; ctx.strokeRect(kx-14,ky-56,keyW-24,560);
    ctx.fillStyle="#dce8f5"; ctx.font="bold 21px system-ui";
    ctx.fillText("Saffir-Simpson",kx,ky-28); ctx.fillText("Hurricane Wind Scale",kx,ky-4);
    ctx.font="18px system-ui"; ctx.fillStyle="#8aa3bd";
    ctx.fillText("Category",kx,ky+26); ctx.fillText("km/h",kx+120,ky+26); ctx.fillText("mph",kx+230,ky+26);
    KEYROWS.forEach((row,i)=>{ const ry=ky+40+i*62;
      ctx.fillStyle=CATCOL[row[0]]; ctx.fillRect(kx,ry,64,50);
      ctx.fillStyle=CATTXT[row[0]]; ctx.font="bold 22px system-ui"; ctx.textAlign="center";
      ctx.fillText(String(row[0]),kx+32,ry+32); ctx.textAlign="left";
      ctx.fillStyle="#dce8f5"; ctx.font="20px system-ui";
      ctx.fillText(row[1],kx+120,ry+22); ctx.fillText(row[2],kx+230,ry+22);
      ctx.fillStyle="#8aa3bd"; ctx.font="15px system-ui"; ctx.fillText("km/h",kx+120+ctx.measureText(row[1]).width+6,ry+22);
      ctx.fillText("mph",kx+230+ctx.measureText(row[2]).width+6,ry+22); });
    ctx.fillStyle="#8aa3bd"; ctx.font="16px system-ui";
    ctx.fillText("Eye read: "+(E.eye&&E.fit?fmtDMSfull(pxToLL(E.eye.x,E.eye.y).lat,true)+" "+fmtDMSfull(pxToLL(E.eye.x,E.eye.y).lon,false):"—"),kx,ky+490);
  }
  if(VIEWS[opts.cs]&&(VIEWS[opts.cs].z!==1||VIEWS[opts.cs].x||VIEWS[opts.cs].y)) ctx.restore();
}
function redrawTrack(){
  const g=cleanRows();
  const n=g.length;
  const wcnt=g.filter(r=>!isNaN(r.wind)).length;
  let nt=$("trkNote");
  nt.textContent = n?n+" of 8 points plotted · "+wcnt+" with wind" : "waiting for data…";
  if(n&&wcnt&&g.every(r=>r.wind<50)) nt.innerHTML+=' <span class="warn">Wind &lt;50 km/h — if the sheet uses knots, multiply by 1.852.</span>';
  if(n===0&&T.rows.length===8&&T.rows[0].time!=="") nt.innerHTML='<span class="bad">CSV header not recognised — check column names, or type the printed sheet below.</span>';
  drawMap($("trkCv").getContext("2d"),1600,1000,g,{key:true,cs:"trk"});
  redrawForecast(g);
}
$("csvBtn").onclick=()=>$("csvFile").click();
$("csvFile").onchange=ev=>{ const f=ev.target.files[0]; if(!f) return;
  const rd=new FileReader(); rd.onload=()=>{ const rows=parseCSV(String(rd.result));
    if(rows) setRows(rows); else alert("Could not find a Time/Lat/Lon header in that CSV — type the sheet into the table instead."); };
  rd.readAsText(f); };
$("csvExBtn").onclick=()=>setRows(parseCSV(EXAMPLE_CSV));
$("rowsClr").onclick=()=>{ T.rows=blankRows(8); renderDataTbl(); saveState(); };

/* ---------------- TAB 3: FORECAST ---------------- */
function modelFeatures(g){
  const f=[];
  for(let k=1;k<g.length;k++) f.push(g[k].lat-g[k-1].lat, g[k].lon-g[k-1].lon,
    g[k].wind-g[k-1].wind, g[k].pres-g[k-1].pres,
    (isNaN(g[k].sst)||isNaN(g[k-1].sst))?0:g[k].sst-g[k-1].sst);
  const L=g[g.length-1];
  let dLa=0,dLo=0,sp=0;
  for(let k=1;k<g.length;k++){ const a=g[k].lat-g[k-1].lat, b=g[k].lon-g[k-1].lon;
    dLa+=a; dLo+=b; sp+=Math.hypot(a,b); }
  dLa/=g.length-1; dLo/=g.length-1; sp/=g.length-1;
  // SST held at the training constant (IBTrACS has no SST; keeps features in-distribution)
  f.push(L.lat,L.lon,L.wind,L.pres,isNaN(L.sst)?28.0:L.sst,sp,Math.atan2(dLo,dLa));
  return f;
}
function modelPredict(g){
  if(!MODEL.W1) return null;
  const x=modelFeatures(g);
  const n=x.map((v,i)=>(v-MODEL.mu[i])/MODEL.sd[i]);
  const h=new Array(MODEL.hidden);
  for(let j=0;j<MODEL.hidden;j++){ let s=MODEL.b1[j];
    for(let i=0;i<x.length;i++) s+=n[i]*MODEL.W1[j*x.length+i];
    h[j]=Math.tanh(s); }
  const out=new Array(MODEL.osd.length);
  for(let k=0;k<out.length;k++){ let s=MODEL.b2[k];
    for(let j=0;j<MODEL.hidden;j++) s+=h[j]*MODEL.W2[k*MODEL.hidden+j];
    out[k]=s*MODEL.osd[k]+MODEL.omu[k]; }
  const pts=[]; let la=g[g.length-1].lat, lo=g[g.length-1].lon;
  for(let k=0;k<4;k++){ la+=out[2*k]; lo+=out[2*k+1]; pts.push({lat:la,lon:lo}); }
  return pts;
}
function persistPredict(g){ // fallback when model weights are absent: damped last-step
  const pts=[]; let la=g[g.length-1].lat, lo=g[g.length-1].lon,
      a=(g[g.length-1].lat-g[g.length-2].lat)*0.9, b=(g[g.length-1].lon-g[g.length-2].lon)*0.9;
  for(let k=0;k<4;k++){ la+=a; lo+=b; pts.push({lat:la,lon:lo}); a*=0.9; b*=0.9; }
  return pts;
}
function bearingWord(lat0,lon0,lat1,lon1){
  const dirs=["N","NNE","NE","ENE","E","ESE","SE","SSE","S","SSW","SW","WSW","W","WNW","NW","NNW"];
  const br=(Math.atan2(lon1-lon0,lat1-lat0)/D2R+360)%360;
  return dirs[Math.round(br/22.5)%16];
}
function buildPrompt(g,fc){
  if(g.length<2) return "Load the 8 data points first.";
  const cd=cadence(g);
  const peak=g.reduce((a,b)=>b.wind>a.wind?b:a);
  const first=g[0], last=g[g.length-1];
  const ssts=g.filter(r=>!isNaN(r.sst)).map(r=>r.sst);
  const pres=g.filter(r=>!isNaN(r.pres)).map(r=>r.pres);
  const lines=[];
  lines.push("Generate a professional meteorological graphic of this hurricane's movement and predicted path.");
  lines.push("");
  lines.push("OBSERVED TRACK — "+g.length+" points, "+cd+" h apart ("+first.time+" to "+last.time+"):");
  g.forEach(r=>lines.push("  "+r.time+": "+fmtDMSfull(r.lat,true)+" "+fmtDMSfull(r.lon,false)+
    " · "+Math.round(r.wind)+" km/h (Cat "+catOf(r.wind)+")"+
    (!isNaN(r.pres)?" · "+Math.round(r.pres)+" mb":"")+(!isNaN(r.sst)?" · SST "+r.sst.toFixed(1)+"°C":"")));
  lines.push("");
  lines.push("MOTION: overall heading "+bearingWord(first.lat,first.lon,last.lat,last.lon)+
    ", peak intensity "+Math.round(peak.wind)+" km/h (Category "+catOf(peak.wind)+") at "+peak.time+
    ", "+(last.wind<peak.wind?"weakening to ":"maintaining ")+Math.round(last.wind)+" km/h (Category "+catOf(last.wind)+") at "+last.time+".");
  if(pres.length) lines.push("PRESSURE: minimum "+Math.round(Math.min(...pres))+" mb at the peak, rising to "+Math.round(last.pres)+" mb — extratropical transition risk.");
  if(ssts.length) lines.push("SST fuel: "+Math.min(...ssts).toFixed(1)+" to "+Math.max(...ssts).toFixed(1)+" °C.");
  lines.push("");
  var trend = g[g.length-1].wind-g[0].wind>0 ? "intensifying" : "weakening";
  var windRange = "from "+Math.round(g[0].wind)+" to "+Math.round(g[g.length-1].wind)+" km/h in "+cd*(g.length-1)+" h";
  var presChg = (isNaN(pres[pres.length-1])||isNaN(pres[0])) ? "" : "from "+Math.round(pres[0])+" to "+Math.round(pres[pres.length-1])+" mb";
  var sstRange = ssts.length ? ssts[0].toFixed(1)+" to "+ssts[ssts.length-1].toFixed(1)+" C" : "—";
  lines.push("FORECAST — derived from the observed wind-speed trend ("+trend+
    " "+windRange+", Category "+catOf(peak.wind)+" peak at "+peak.time+
    "), pressure change ("+presChg+"), and sea surface temperature ("+sstRange+").");
  lines.push("Model: locally-trained expert neural path model (MLP, "+MODEL.n_in+"-input, trained on NOAA IBTrACS historical tracks, runs fully offline). Predicted "+cd+" h steps:");
  fc.forEach((p,i)=>lines.push("  F"+(i+1)+": "+fmtDMSfull(p.lat,true)+" "+fmtDMSfull(p.lon,false)));
  lines.push("");
  lines.push("RENDER: dark ocean map with 1° graticule, solid observed track (8 markers labelled with time and wind speed, colour-coded by Saffir-Simpson category), dashed yellow forecast line through F1-F4 with a uncertainty cone, category key, title 'Track + AI Forecast'.");
  return lines.join("\\n");
}
function redrawForecast(pre){
  const g=pre||cleanRows();
  const fcCv=$("fcCv"), ctx=fcCv.getContext("2d");
  if(g.length<2){ drawMap(ctx,1600,1000,[],{key:false,cs:"fc"}); $("fcNote").textContent="needs the 8 points from tab 2"; return; }
  const mp=modelPredict(g);
  const fc=mp||persistPredict(g);
  $("fcNote").innerHTML = mp?'<span class="good">expert MLP model (IBTrACS-trained) generated '+fc.length+' forecast points</span>'
    :'<span class="warn">model weights not embedded — damped-persistence fallback</span> '+fc.length+' points';
  drawMap(ctx,1600,1000,g,{key:true,forecast:fc,cs:"fc"});
  $("promptBox").value=buildPrompt(g,fc);
  return fc;
}
$("fcRun").onclick=()=>redrawForecast();
$("pngTrack").onclick=()=>$("trkCv").toBlob(b=>{ const a=document.createElement("a");
  a.href=URL.createObjectURL(b); a.download="hurricane_track.png"; a.click(); });
$("pngFc").onclick=()=>$("fcCv").toBlob(b=>{ const a=document.createElement("a");
  a.href=URL.createObjectURL(b); a.download="hurricane_ai_graphic.png"; a.click(); });
$("copyPrompt").onclick=()=>{ $("copyPrompt").textContent="Copied ✓";
  navigator.clipboard.writeText($("promptBox").value).catch(()=>{});
  setTimeout(()=>$("copyPrompt").textContent="Copy prompt",1500); };

/* interactive pan/zoom for the track + forecast maps (drawMap reads VIEWS)
   wheel zooms at the cursor, drag pans, +/- zoom at centre, Reset restores fit */
const VIEWS={};
function bindMap(id,W,H){
  const cv=$(id), V=VIEWS[id]={z:1,x:0,y:0}, pre=id.endsWith("Cv")?id.slice(0,-2):id;
  cv.addEventListener("wheel",ev=>{ ev.preventDefault(); if(!E.img&&!T.rows.length) return;
    const r=cv.getBoundingClientRect();
    const u=(ev.clientX-r.left)*(W/r.width), v=(ev.clientY-r.top)*(H/r.height);
    const nz=Math.min(20,Math.max(0.5,V.z*(ev.deltaY<0?1.25:0.8)));
    V.x=u-nz*(u-V.x)/V.z; V.y=v-nz*(v-V.y)/V.z; V.z=nz; redrawTrack(); },{passive:false});
  let dr=null;
  cv.addEventListener("mousedown",e=>{ dr={x:e.clientX,y:e.clientY,vx:V.x,vy:V.y,m:false}; });
  window.addEventListener("mousemove",e=>{ if(!dr) return;
    if(Math.hypot(e.clientX-dr.x,e.clientY-dr.y)>3) dr.m=true;
    if(dr.m){ const r=cv.getBoundingClientRect();
      V.x=dr.vx+(e.clientX-dr.x)*(W/r.width); V.y=dr.vy+(e.clientY-dr.y)*(H/r.height);
      redrawTrack(); } });
  window.addEventListener("mouseup",()=>{ dr=null; });
  const zoom=f=>{ const u=W/2, v=H/2, nz=Math.min(20,Math.max(0.5,V.z*f));
    V.x=u-nz*(u-V.x)/V.z; V.y=v-nz*(v-V.y)/V.z; V.z=nz; redrawTrack(); };
  $(pre+"ZoIn").onclick=()=>zoom(1.35); $(pre+"ZoOut").onclick=()=>zoom(1/1.35);
  $(pre+"ZoRst").onclick=()=>{ V.z=1; V.x=0; V.y=0; redrawTrack(); };
}
bindMap("trkCv",1600,1000); bindMap("fcCv",1600,1000);

/* ---------------- tabs ---------------- */
function show(id){ ["Eye","Track","Forecast"].forEach(t=>{
  $("sec"+t).classList.toggle("on",t===id); $("tab"+t).classList.toggle("on",t===id); });
  if(id==="Eye") drawEye(); }
$("tabEye").onclick=()=>show("Eye"); $("tabTrack").onclick=()=>show("Track"); $("tabForecast").onclick=()=>show("Forecast");
/* keyboard shortcuts under time pressure */
window.addEventListener("keydown",ev=>{
  if(ev.target.tagName==="INPUT"||ev.target.tagName==="TEXTAREA") return;
  if(ev.key==="1") show("Eye"); else if(ev.key==="2") show("Track"); else if(ev.key==="3") show("Forecast");
  else if(ev.key==="l"||ev.key==="L"){ ev.preventDefault(); $("lockBtn").click(); }
  else if(ev.key==="Enter"||ev.key===" "){ ev.preventDefault(); timerInt?timerStop():timerStart(); } });

/* ---------------- selftest ---------------- */
function selftest(){
  const out=[]; let fails=0;
  const ok=(name,cond)=>{ out.push((cond?"PASS ":"FAIL ")+name); if(!cond) fails++; };
  const near=(a,b,e)=>Math.abs(a-b)<=e;
  ok("parseDMS 30o13' N", near(parseDMS("30o13' N"),30+13/60,1e-6));
  ok("parseDMS 76°35' W negative", near(parseDMS("76°35' W"),-(76+35/60),1e-6));
  ok("parseDMS 18 28 N", near(parseDMS("18 28 N"),18+28/60,1e-6));
  ok("parseDMS decimal 30.2167", near(parseDMS("30.2167"),30.2167,1e-4));
  ok("parseDMS 18N", near(parseDMS("18N"),18,1e-9));
  ok("fmtDMS 18.466667 -> 18 28 00", fmtDMS(18.4666667)==="18° 28' 00\\u0022");
  ok("fmtDMS carry", fmtDMS(29.9999999)==="30° 00' 00\\u0022");
  ok("fmtDMSfull W", fmtDMSfull(-153.183333,false)==="153° 11' 00\\u0022 W");
  const cats=[141,160,163,194,202,170,148,131].map(catOf);
  ok("categories example table", JSON.stringify(cats)===JSON.stringify([1,2,2,3,3,2,1,1]));
  ok("cat boundary 61/62", catOf(61)==="TD"&&catOf(62)==="TS");
  ok("cat boundary 118/119", catOf(118)==="TS"&&catOf(119)===1);
  ok("cat boundary 251/252", catOf(251)===4&&catOf(252)===5);
  // typing a label must not rebuild the input (focus bug): same element after edit
  E.cal=[{x:100,y:100,latEl:Object.assign(document.createElement("input"),{value:"18 N"}),
          lonEl:Object.assign(document.createElement("input"),{value:"153 W"})}];
  renderCalTable();
  const liveInput=$("calTbl").querySelector("tbody input");
  E.cal[0].latEl.value="19 N"; eyeFit();
  ok("label typing keeps input focus", $("calTbl").querySelector("tbody input")===liveInput);
  E.cal=[];
  // collinear clicks are detected and blocked; a proper quad is accepted
  const mkIn=v=>Object.assign(document.createElement("input"),{value:v});
  E.cal=[{x:0,y:0,latEl:mkIn("20 N"),lonEl:mkIn("156 W")},
         {x:200,y:200,latEl:mkIn("19 N"),lonEl:mkIn("155 W")},
         {x:400,y:400,latEl:mkIn("18 N"),lonEl:mkIn("154 W")}];
  renderCalTable(); eyeFit();
  ok("collinear cal blocked", E.degen===true&&E.fit===null);
  E.cal.push({x:0,y:400,latEl:mkIn("18 N"),lonEl:mkIn("156 W")});
  renderCalTable(); eyeFit();
  ok("quad cal accepted", E.degen===false&&E.fit!==null);
  E.eye={x:200,y:300}; updEyeOut();
  ok("readout 18N30 155W00", /18° 30' 00"/.test($("eyeOut").textContent)&&/155° 00' 00"/.test($("eyeOut").textContent));
  E.cal=[]; E.eye=null;
  // affine exactness
  const pts=[{x:100,y:120},{x:800,y:120},{x:800,y:600},{x:100,y:600}];
  const lats=pts.map(p=>20-0.01*p.y), lons=pts.map(p=>-150+0.01*p.x);
  const fl=fitAffine(pts,lats), fo=fitAffine(pts,lons);
  ok("affine exact", fl&&near(fl[0]+fl[1]*450+fl[2]*360,16.4,1e-6)&&near(fo[0]+fo[1]*450+fo[2]*360,-145.5,1e-6));
  // time parse + unwrap
  ok("parseTime 10:00 AM", parseTime("10:00 AM")===10);
  ok("parseTime 12:00 AM", parseTime("12:00 AM")===0);
  ok("parseTime 12:00 PM", parseTime("12:00 PM")===12);
  // csv parse of manual example
  const rows=parseCSV(EXAMPLE_CSV);
  ok("csv 8 rows", rows&&rows.length===8);
  const g=rows.map(r=>({time:r.time,lat:parseDMS(r.lat),lon:parseDMS(r.lon),wind:num(r.wind),
    pres:num(r.pres),sst:num(r.sst),h:parseTime(r.time)}));
  let prev=null; g.forEach(r=>{ if(prev!=null&&r.h<prev) r.h+=24; prev=r.h; });
  ok("time unwrap 10->24", g[0].h===10&&g[7].h===24);
  ok("csv lat parse", near(g[0].lat,30+13/60,1e-6));
  // model / forecast
  if(MODEL.W1){
    const mp=modelPredict(g);
    ok("model gives 4 points", mp&&mp.length===4);
    ok("model sane (<2deg/step)", mp&&mp.every((p,i)=>{ const q=i?mp[i-1]:g[7]; return Math.hypot(p.lat-q.lat,p.lon-q.lon)<2; }));
    ok("model continuity (F1 keeps moving)", mp&&((mp[0].lat-g[7].lat)*(g[7].lat-g[6].lat)+(mp[0].lon-g[7].lon)*(g[7].lon-g[6].lon))>0);
    ok("model total drift <8deg", mp&&Math.hypot(mp[3].lat-g[7].lat,mp[3].lon-g[7].lon)<8);
    if(EVAL_CSV.length>4){ const er=parseCSV(EVAL_CSV);   // real-storm blind CSV (server-injected)
      ok("eval csv 8 rows", er&&er.length===8);
      const eg=er.map(r=>({time:r.time,lat:parseDMS(r.lat),lon:parseDMS(r.lon),
        wind:num(r.wind),pres:num(r.pres),sst:num(r.sst),h:parseTime(r.time)}));
      let pv=null; eg.forEach(r=>{ if(pv!=null&&r.h<pv) r.h+=24; pv=r.h; });
      const ef=modelPredict(eg);
      ok("eval csv model 4 pts", ef&&ef.length===4);
      ok("eval csv model sane (<3deg/step)", ef&&ef.every((p,i)=>{
        const q=i?ef[i-1]:eg[7]; return Math.hypot(p.lat-q.lat,p.lon-q.lon)<3; })); }
  } else out.push("SKIP model (weights not embedded yet)");
  out.push(fails?"SELFTEST FAILED "+fails:"SELFTEST OK "+out.length);
  return out.join("\\n");
}
if(location.search.indexOf("selftest")>=0){
  setRows(parseCSV(EXAMPLE_CSV));
  const pre=$("selftest"); pre.style.display="block"; pre.textContent=selftest();
}
setRows(blankRows(8));
const h=(location.hash||"").toLowerCase();
show(h.includes("track")?"Track":h.includes("forecast")?"Forecast":"Eye");
</script></body></html>
'''


HERE = os.path.dirname(os.path.abspath(__file__))


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path not in ("/", "/index.html"):
            self.send_response(404)
            self.end_headers()
            return
        body = PAGE
        qs = parse_qs(parsed.query)
        ev = qs.get("eval", [""])[0]
        if re.fullmatch(r"[A-Za-z0-9._-]+", ev):  # sanitize: serve only known eval CSVs
            try:
                with open(os.path.join(HERE, "eval_data", ev), encoding="utf-8") as f:
                    body = body.replace('/*EVAL_CSV_START*/""/*EVAL_CSV_END*/',
                                        '/*EVAL_CSV_START*/%s/*EVAL_CSV_END*/' % json.dumps(f.read()))
            except OSError:
                pass
        data = body.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = "http://127.0.0.1:%d/" % srv.server_address[1]
    print("Hurricane Tracker -> " + url + "   (Ctrl-C to stop)")
    threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
