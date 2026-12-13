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
<div style="display:flex;gap:8px;margin-top:8px">
<button class="act" id="pngTrack">Export track PNG</button>
<span class="note" id="trkNote">waiting for data…</span>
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
<div style="display:flex;gap:8px;margin-top:8px;flex-wrap:wrap">
<button class="act" id="fcRun">Run model</button>
<button class="act" id="pngFc">Export AI graphic PNG</button>
<span class="note" id="fcNote"></span>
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
{"n_in":42,"hidden":32,"mu":[0.128931,-0.241892,1.270787,-0.448117,0.0,0.129981,-0.233426,1.156872,-0.406372,0.0,0.131675,-0.225727,1.02175,-0.373704,0.0,0.133657,-0.21745,0.895002,-0.325223,0.0,0.135845,-0.209775,0.728409,-0.281252,0.0,0.138214,-0.201111,0.577321,-0.227591,0.0,0.140743,-0.192288,0.397517,-0.180519,0.0,12.910519,16.99124,110.373983,983.017425,28.0,0.475745,-0.673435],"sd":[0.282018,0.439076,6.038445,2.526232,1.0,0.281966,0.412157,6.083247,2.535641,1.0,0.277328,0.408127,6.16072,2.571379,1.0,0.278767,0.405783,6.181278,2.588829,1.0,0.28365,0.41289,6.307094,2.636977,1.0,0.291014,0.422441,6.347603,2.657389,1.0,0.298752,0.434764,6.43831,2.691877,1.0,16.489184,108.769462,53.869786,22.81943,1.0,0.250467,1.287047],"omu":[0.143451,-0.182761,0.146376,-0.172648,0.149258,-0.162191,0.153166,-0.149398],"osd":[0.305945,0.447017,0.316991,0.465386,0.325978,0.475042,0.342693,0.508448],"W1":[0.088232,-0.026459,-0.063068,-0.056146,0.167509,0.031435,0.105682,0.08295,0.098073,0.126709,-0.174467,-0.231258,0.036746,-0.005379,-0.269473,0.056192,-0.065788,0.049461,0.068086,0.320667,-0.029146,-0.0454,-0.03041,-0.06751,-0.145129,0.085571,0.299468,0.042071,0.076072,0.403096,0.06999,-0.029306,0.026707,0.028829,-0.065212,0.153059,-0.082328,0.058153,-0.011175,-0.093815,0.066998,-0.103446,0.086252,0.052565,-0.080336,-0.018688,-0.011664,0.067654,-0.160586,0.009383,-0.011525,-0.072816,-0.131206,-0.046709,-0.03349,0.059412,-0.043086,0.140782,0.007271,0.073329,-0.07644,-0.00304,0.020857,-0.016348,-0.058325,0.05139,-0.216209,0.025447,-0.260287,0.053121,-0.003314,0.284718,0.089839,0.710405,-0.082058,-0.003744,0.086592,0.079645,0.039758,-0.02877,0.020788,-0.257527,-0.13499,0.161052,0.011104,-0.165961,0.102122,0.145563,-0.08326,-0.08839,0.17858,0.048642,-0.017077,0.532608,-0.103722,0.080419,-0.012352,-0.013268,-0.006913,0.063067,-0.476748,0.031048,0.103025,-0.04282,-0.055657,0.072033,-0.057764,-0.065215,0.46093,-0.053726,0.003338,-0.004545,-0.011247,-0.041338,0.344518,0.129839,-0.032403,-0.085846,0.000232,-0.828899,-0.022388,0.005528,-0.087521,0.063242,-0.019064,0.172781,0.032837,-0.068227,0.083708,0.042221,-0.093278,-0.219967,-0.001201,-0.083275,-0.027887,-0.172494,0.042614,-0.272003,0.107655,0.109105,-0.267458,-0.082527,0.009391,-0.026653,-0.12082,0.017751,0.041624,-0.409813,-0.008397,0.039653,0.066066,0.109326,0.41643,0.091453,-0.027053,-0.29913,-0.204462,-0.102356,-0.244456,-0.115561,-0.101702,0.048585,0.104954,0.010019,0.092429,-0.102775,-0.156943,-0.324319,0.117717,-0.158754,0.049078,0.004853,-0.575892,0.135729,-0.053076,-0.014006,0.02393,0.069333,-0.203215,0.079918,-0.07187,-0.058048,0.058941,-0.013598,-0.161414,0.037355,0.032415,0.300428,-0.193452,0.131873,-0.074507,-0.062705,-0.138072,0.090639,-0.156261,-0.055838,-0.00999,0.168216,-0.145131,0.227756,0.098684,0.022071,-0.082984,0.20036,-0.02999,0.064323,-0.045882,-0.05754,-0.029325,-0.059532,-0.137367,-0.007062,0.098554,0.122083,-0.030049,-0.144004,-0.018691,0.010454,-0.007418,-0.015488,0.090341,-0.29934,0.04213,-0.074887,0.162368,0.097138,-0.107419,-0.038746,0.092605,0.116859,0.194878,-0.020789,0.012448,-0.052327,0.227921,0.298074,-0.149199,0.007107,0.049993,-0.179895,-0.020374,0.42907,-0.035755,-0.071635,-0.278222,-0.270867,0.023447,0.023786,0.05091,-0.030261,-0.016887,0.226392,0.071845,-0.481641,0.157758,0.138354,0.306103,0.150228,-0.066451,-0.039353,-0.038923,-0.106959,-0.051538,0.160196,0.082724,0.037496,-0.358705,0.021405,0.031701,0.050905,0.008715,0.141358,0.071758,0.180432,-0.060344,-0.027032,0.174823,-0.043381,-0.418531,-0.025016,-0.093955,-0.104634,-0.280458,0.193082,-0.275492,-0.160702,-0.111177,-0.039789,-0.126843,0.188983,0.123195,0.03872,0.292993,0.001912,0.037791,-0.044901,-0.046916,0.014052,0.122304,-0.031499,0.005514,0.028748,0.066316,0.074503,0.522717,0.115513,0.127861,-0.003083,0.646661,-0.022831,0.046741,0.118042,0.03236,-0.428906,0.135271,0.21304,-0.08084,0.034081,-0.07585,-0.34179,-0.006032,0.029788,-0.098787,0.151202,-0.410832,-0.562829,-0.01211,0.11463,-0.255617,0.154446,-0.118739,0.135291,-0.091381,-0.118674,0.164812,0.044179,-0.260202,0.104685,0.030772,-0.073132,0.266237,-0.248278,-0.113611,0.062355,0.125933,-0.161051,-0.296812,-0.234155,-0.058316,-0.118275,0.081626,0.294202,0.057328,-0.061836,-0.026025,-0.207506,-0.255817,-0.179859,0.012344,0.016839,0.053862,0.301483,0.165224,0.061179,0.070904,0.039277,0.137266,0.454247,0.047155,-0.007065,0.04286,0.283718,-0.009015,0.069524,0.003093,-0.390483,-0.029659,0.08417,0.020694,0.004182,0.078923,0.034978,0.315246,0.021295,0.061064,-0.05146,-0.016101,0.262246,-0.345204,-0.027835,0.102002,0.032515,-0.180234,0.371712,0.166853,-0.011055,-0.005981,0.053803,-0.000864,0.075096,-0.047239,-0.076344,0.353205,0.210403,0.020987,0.004304,0.081296,0.297854,0.304102,-0.396416,0.064862,-0.034692,0.015028,-0.129312,-0.079879,-0.378382,-0.384627,-0.016876,0.02265,0.146512,0.02372,0.299578,0.196986,0.202482,0.146562,-0.153577,-0.179267,-0.083471,-0.017785,0.120049,0.097983,0.078652,-0.105461,-0.108414,0.300668,-0.23376,-0.192362,0.135479,0.164463,-0.244053,0.161665,-0.192454,0.081667,-0.025907,-0.374531,-0.063175,-0.046213,-0.012685,-0.052122,0.0561,0.158393,0.334147,-0.28444,-0.198331,-0.064784,-0.09135,-0.198395,0.258235,0.195429,-0.524133,-0.029116,-0.064388,0.093859,0.018703,-0.133549,-0.052892,-0.1279,0.035439,-0.125804,0.117486,-0.038376,-0.217913,-0.022511,0.239837,-0.181719,-0.02145,-0.127779,0.017726,-0.096259,0.011489,-0.140237,0.165709,0.05122,0.626584,-0.054265,0.063629,-0.128724,-0.674717,-0.173823,-0.041838,-0.0687,0.343892,0.705861,-0.339859,-0.053143,-0.129784,0.005582,0.109849,0.156575,-0.011153,5.9e-05,-0.470315,-0.143035,-0.081472,0.036246,0.22221,-0.170298,-0.105943,-0.220678,0.030439,0.18475,0.149418,0.123053,-0.081284,-0.074967,-0.055787,-0.145976,-0.115336,0.312227,0.060391,-0.089822,0.091423,0.025751,-0.115479,-0.170812,0.032833,-0.072116,-0.143476,-0.082898,-0.401405,-0.340392,-0.051632,0.068645,0.168921,0.462467,0.050146,-0.119082,-0.227972,-0.052204,0.237294,0.122152,0.186295,-0.100995,-0.080314,-0.061489,-0.117617,0.174581,0.132984,0.003633,0.103203,-0.530391,-0.010071,0.23985,0.031485,-0.028139,0.035002,-0.072964,-0.05935,-0.068019,0.021987,-0.250416,-0.061647,-0.042733,0.001821,-0.053677,-0.053497,-0.007647,-0.010795,0.20273,0.043363,-0.047248,-0.046714,-0.260228,-0.243371,-0.093289,-0.20678,-0.091014,0.019066,0.003875,0.012061,-0.175317,0.063728,0.016637,-0.112029,-0.098877,0.066502,-0.019856,0.050967,0.0029,-0.049375,0.010433,0.029379,0.216949,0.012784,0.087528,0.099219,0.034319,-0.20647,-0.020559,-0.057172,-0.137468,-0.013181,-0.076359,-0.032843,-0.027233,0.210246,0.14588,0.019337,0.208586,0.06084,-0.16575,-0.094657,-0.458954,0.367635,0.874833,0.22212,0.188437,0.07714,-0.519419,-0.840663,-0.183673,-0.116614,0.023887,-0.296056,0.040861,-0.085725,-0.161013,0.095782,-0.052409,-0.029277,0.058746,-0.080363,-0.041874,-0.091504,-0.030607,-0.036626,-0.138695,-0.044693,0.007946,0.083546,0.107177,0.00392,-0.098566,-0.11609,0.34626,0.042095,-0.024424,-0.04877,0.051662,0.230025,-0.097201,0.116381,-0.015144,-0.045852,-0.098156,-0.308431,-0.008594,0.000405,0.079721,0.102652,0.031481,0.547342,0.110007,0.003688,0.117608,0.051413,-0.02039,-0.039473,-0.023315,0.11654,-0.060589,-0.157981,0.035646,0.027571,-0.040862,-0.082898,0.204202,-0.067144,-0.000704,0.04996,-0.05702,0.148529,0.216675,0.029023,-0.022093,0.068482,0.005347,-0.023969,-0.091644,-0.344871,-0.076618,0.206573,-0.113853,0.202837,-0.008203,-0.324748,0.102483,0.145861,0.109187,0.127343,-0.074266,0.087427,0.027229,-0.226797,-0.299898,0.002874,0.230493,-0.053634,0.057473,0.05925,-0.082234,-0.141603,0.020175,-0.045298,0.041755,0.112736,0.101414,0.128715,0.4764,0.263173,-0.123094,-0.013485,-0.024488,-0.303712,0.04582,0.104417,-0.082975,-0.13528,-0.093726,-0.027209,-0.151921,0.206122,0.253217,0.48188,0.102074,-0.02369,-0.006232,-0.10847,-0.043564,-0.454325,-0.13116,-0.216015,-0.066007,-0.114167,0.270025,0.039223,-0.101853,-0.183923,-0.189561,-0.21567,-0.334444,0.231295,0.14887,0.558437,0.040919,-0.069048,-0.216197,-0.548743,0.032846,0.096819,0.086621,-0.118723,0.165673,0.1956,0.107304,-0.048544,0.136221,0.333562,-0.072132,-0.075892,0.370696,-0.04386,-0.226769,0.103879,0.081173,-0.356916,-0.001895,0.092201,0.099276,0.153841,-0.118957,0.250145,0.104978,0.051204,-0.132498,-0.061265,-0.387209,-0.007174,-0.064284,0.170127,-0.000783,0.229428,-0.004566,0.142327,0.037049,0.082806,0.174166,-0.009137,-0.039585,-0.033177,0.102556,0.088325,0.136429,-0.060629,-0.031586,-0.074841,0.014093,-0.147583,0.039439,0.048337,-0.040705,-0.05296,0.11929,-0.115965,-0.010239,0.098186,0.068774,-0.245416,0.039619,0.079644,-0.049799,-0.106683,-0.099155,0.168223,0.073163,-0.138994,-0.052858,-0.047899,0.091116,-0.077817,0.0005,-0.020222,-0.228313,-0.052695,-0.011898,0.016328,-0.13868,0.162779,0.088805,0.030017,0.033774,0.010045,-0.070698,-0.039908,-0.056006,0.01899,0.077025,0.138659,0.02428,-0.111748,0.025532,-0.198796,-0.110582,-0.044082,-0.017199,-0.000573,0.061994,0.008237,0.006143,-0.093622,0.31288,0.20227,-0.038223,-0.073618,0.059776,0.023464,0.064844,0.017248,0.120014,-0.027838,-0.555042,-0.006351,0.044934,-0.082588,0.155016,-0.17566,0.05294,-0.063146,-0.076929,-0.385776,-0.010544,-0.096385,-0.150145,0.021217,0.033889,0.014763,0.007635,0.230265,0.085083,-0.126723,0.113674,-0.32598,0.049605,-0.300191,0.190702,-0.106502,-0.067281,-0.016555,0.430625,0.237971,0.118853,0.309343,0.057867,-0.340795,-0.025393,0.174044,-0.062339,-1.124226,-0.308061,-0.236031,0.166642,0.091109,0.945781,0.394947,0.366049,-0.032223,-0.230368,-0.060354,-0.017833,-0.121377,-0.03578,0.074492,-0.035366,-0.022213,-0.022628,-0.020337,-0.046183,-0.032162,0.416904,0.065551,0.038635,0.035886,-0.009839,0.098911,-0.026065,0.033376,0.006175,0.02972,0.21485,-0.005028,0.01999,0.038442,0.026787,0.148655,0.099357,-0.031481,0.006165,0.038482,0.444499,-0.01931,0.072129,-0.024266,0.011082,-0.069889,0.254932,0.074355,0.131861,0.097976,-0.0364,-0.064862,-0.00676,-0.101499,-0.007665,0.349079,-0.034151,-0.018214,0.057623,-0.172621,0.22908,0.115667,0.25847,-0.080159,0.112129,-0.116688,0.081681,-0.197716,0.240992,-0.357478,0.055741,-0.108286,-0.253265,-0.018111,-0.037473,0.104814,0.186186,-0.236164,-0.306687,0.275105,-0.163976,-0.277777,0.21579,-0.027992,0.291868,-0.168159,0.058831,-0.018509,-0.18431,-0.380264,-0.003601,-0.149166,-0.19829,0.140761,0.007754,0.204303,-0.01289,0.332812,0.122404,0.216533,-0.004908,-0.171336,-0.005316,0.025174,0.006252,-0.004353,0.043842,0.106129,0.021997,0.014539,0.016421,-0.039339,-0.066086,-0.018255,0.489683,-0.040325,-0.094696,-0.029017,0.011736,-0.193398,0.228209,0.150684,0.010898,0.001664,-0.026696,0.242317,-0.024086,0.064109,0.036662,0.259426,-0.287254,-0.158286,-0.006356,0.033367,0.043154,-0.094486,0.011728,-0.031683,-0.039614,-0.421304,0.041715,0.024318,0.056842,-0.221659,-0.081446,-0.045387,0.022564,-0.09966,0.112544,0.007775,-0.011718,0.631854,0.108289,0.053314,-0.113889,-0.070082,0.193871,0.201538,-0.175089,0.037519,-0.039721,0.458235,-0.101537,-0.020657,-0.040862,-0.090463,0.022969,-0.019431,0.203058,-0.101607,0.013704,-0.036368,-0.189422,0.233689,-0.057425,-0.198448,-0.007862,0.519088,0.133271,0.09272,-0.139539,0.27556,0.009804,-0.213123,0.031389,-0.048113,0.088127,0.069971,-0.108711,-0.054613,0.013648,-0.049677,-0.028954,0.281298,-0.005734,-0.001032,0.108697,0.087738,0.364362,0.213161,0.079797,-0.021972,-0.001315,0.110562,-0.048725,0.00865,0.008788,0.062894,-0.415475,-0.119929,-0.018141,0.156528,0.05081,-0.128171,0.018078,-0.376234,-0.184124,-0.063374,0.194688,0.174186,-0.023853,-0.192035,-0.097634,-0.376021,-0.003405,0.060801,0.106847,-0.11967,0.103622,0.070463,-0.250581,0.04374,-0.017015,-0.021796,0.039705,0.042245,-0.071869,0.000153,0.025872,-0.05518,0.086681,-0.097755,0.04644,-0.090508,-0.001945,-0.231996,0.015977,-0.096524,0.118242,0.081536,-0.048591,-0.253376,-0.044514,-0.025233,-0.045571,0.130904,0.163761,-0.038162,0.183971,0.169045,0.108472,0.00948,-0.114235,0.082696,0.107571,0.477737,0.029807,0.734255,-0.08372,-0.052129,-0.063084,-0.081061,0.21876,0.082988,-0.034048,-0.003413,-0.056785,0.161448,0.087076,-0.045696,0.086294,0.118999,-0.011095,-0.005594,-0.227524,-0.028983,-0.053442,-0.231004,0.159866,-0.058031,-0.029859,-0.026147,0.269888,-0.119562,-0.096684,-0.011009,-0.003475,-0.212913,0.011985,-0.030865,-0.032946,-0.085103,-0.097504,-0.239048,0.025338,-0.015739,0.0514,0.166208,-0.148663,-0.530187,-0.001706,-0.082481,-0.043901,-0.024091,0.041153,-0.039317,0.172447,0.098718,0.026326,0.31129,-0.117883,0.370697,-0.121609,-0.048741,-0.062939,0.024187,0.061578,0.029041,-0.013338,0.202012,-0.104612,0.008027,0.104575,0.042795,-0.096287,-0.57036,0.366054,-0.20613,-0.053888,0.522504,0.869286,-1.024282,0.157964,0.064311,-0.248336,-0.081658,0.024662,0.032536,0.02402,-0.044193,0.084286,0.002017,0.068937,-0.05996,0.070736,0.046255,-0.150562,-0.076681,0.292166,0.004201,-0.002621,-0.198562,-0.079278,-0.006137,0.042059,0.07883,0.401573,0.021418,-0.376386,-0.121487,-0.052835,-0.171001,-0.154676,0.131866,0.12992,0.118182,0.427799,-0.58992,-0.67213,0.099127,-0.011469,0.171111,0.846731,0.651652,-0.077972,0.020223,0.194138,-0.127217,0.030325,0.099924,0.127596,0.075222,0.025491,0.120255,-0.033751,0.578126,0.158611,0.11518,-0.202698,0.194412,-0.000493,0.002049,0.009103,-0.139772,-0.216263,-0.328715,-0.080138,0.006651,-0.432385,-0.07663,0.27474,0.066371,0.014004,-0.04178,0.013852,-0.659352,0.171928,0.191347,0.075386,-0.286311,0.061072,0.06082,-0.048424,-0.200459,-0.280724,-0.096393,0.015927,0.178682,0.216742,-0.341497,-0.076056,0.138412,0.287854,-0.05574,-0.260205,0.232723],"b1":[-0.411432,-0.172278,-0.779138,-0.511636,-0.805847,0.162327,0.116476,-0.191201,0.545793,0.366209,-0.065318,0.346058,-0.657761,0.103361,0.70657,-0.84331,-0.005797,0.017232,-0.136762,-0.466793,0.148753,-0.063343,-0.230019,-0.437938,-0.276731,-0.404534,0.676302,0.137502,0.255871,-0.014101,-0.169218,-0.077916],"W2":[0.533039,0.306733,-0.359723,0.116357,-0.036475,0.171023,-0.166851,-0.096022,-0.178816,0.22546,0.242462,0.356661,-0.251289,-0.542974,-0.28981,-0.382235,0.43702,0.104901,-0.085656,0.712544,-0.123045,0.469745,0.406087,-0.22473,0.698797,0.378703,0.113289,-0.044748,-0.090866,0.32166,0.382121,0.074289,0.163116,0.151979,-0.071173,-0.356195,-0.559592,-0.27958,0.328292,-0.134089,0.009949,0.400144,0.307482,0.144375,-0.215296,-0.076564,-0.417982,0.376205,0.109704,-0.237942,0.404425,0.202745,0.86581,0.012726,0.772272,0.1531,-0.941514,0.132743,-0.515409,-0.270392,-0.248261,-0.515319,0.435405,0.149632,0.567501,0.44508,-0.509918,-0.032096,0.273517,0.352711,-0.137717,-0.115386,-0.348296,0.255745,0.368946,0.229821,-0.380683,-0.6243,-0.412714,-0.545774,0.440441,-0.02981,-0.069595,0.507004,0.006626,0.507371,-0.034579,-0.259847,0.573961,0.424158,-0.066484,-0.27439,-0.174728,0.468872,0.344552,0.104889,0.303579,0.018116,0.020561,-0.33655,-0.934675,-0.566896,0.297097,-0.254371,0.00797,0.521959,0.289008,0.252079,-0.400743,-0.091117,-0.43044,0.218984,0.153236,-0.193587,0.430972,0.145955,0.727854,0.11239,0.728262,0.283981,-0.597254,0.343913,-0.608683,-0.278753,-0.328208,-0.669356,0.413209,0.226761,0.692311,0.343664,-0.509386,0.013556,0.022751,0.313701,-0.270808,-0.215118,-0.430994,0.124236,0.12721,0.250489,-0.208973,-0.661225,-0.569531,-0.528458,0.242984,0.131343,0.050242,1.062855,0.297529,0.330548,-0.119059,-0.330901,0.34417,0.322683,0.316569,-0.09774,-0.088402,0.265598,0.408537,0.083667,0.364369,-0.033671,0.088715,-0.514949,-0.796771,-0.550285,0.43575,-0.269229,-0.022202,0.507768,0.468956,0.304916,-0.492241,-0.079407,-0.43554,0.15667,0.248288,-0.398002,0.401157,-0.083543,0.509349,0.249324,0.704982,0.25689,-0.371303,0.455028,-0.732605,-0.410306,-0.408775,-0.646397,0.282694,0.304214,0.598718,0.282007,-0.568535,0.031173,-0.071554,0.218452,-0.345482,-0.268162,-0.430153,0.333079,0.072164,0.251245,-0.389058,-0.666459,-0.499079,-0.579488,0.20862,0.233114,0.110386,0.735763,0.068969,0.330114,-0.30524,-0.176685,0.554276,0.499278,-0.064069,-0.295196,-0.242319,0.204086,0.489308,0.156976,0.487885,-0.061923,0.155306,-0.505002,-0.915627,-0.691336,0.361297,-0.345941,-0.076029,0.496238,0.485346,0.345978,-0.447074,-0.115059,-0.669794,0.074988,0.326118,-0.379067,0.411728,-0.016533,0.47761,0.410259,0.529042,0.244512,0.066212,0.395568,-0.727477,-0.469898,-0.548059,-0.724463,0.144183,0.316161],"b2":[0.445347,0.258614,0.443084,0.123213,0.401022,0.198348,0.359494,0.433378]}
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
  const sx=(ev.clientX-r.left)*(eyeCv.width/r.width), sy=(ev.clientY-r.top)*(eyeCv.height/r.height);
  lp.fillStyle="#000"; lp.fillRect(0,0,170,170);
  const z=Math.min(12,E.scale*3);
  lp.save(); lp.translate(85,85); lp.scale(z,z); lp.translate(-sx,-sy);
  lp.drawImage(E.img,E.ox/E.scale,E.oy/E.scale,E.w/E.scale,E.h/E.scale); lp.restore();
  lp.strokeStyle="#ff5d5d"; lp.beginPath(); lp.moveTo(85,70); lp.lineTo(85,100);
  lp.moveTo(70,85); lp.lineTo(100,85); lp.stroke();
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
  // sea tint
  const gr=ctx.createLinearGradient(0,0,0,H); gr.addColorStop(0,"#0d2438"); gr.addColorStop(1,"#071726");
  ctx.fillStyle=gr; ctx.fillRect(0,0,W-keyW||W,H);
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
}
function redrawTrack(){
  const g=cleanRows();
  const n=g.length;
  const wcnt=g.filter(r=>!isNaN(r.wind)).length;
  let nt=$("trkNote");
  nt.textContent = n?n+" of 8 points plotted · "+wcnt+" with wind" : "waiting for data…";
  if(n&&wcnt&&g.every(r=>r.wind<50)) nt.innerHTML+=' <span class="warn">Wind &lt;50 km/h — if the sheet uses knots, multiply by 1.852.</span>';
  if(n===0&&T.rows.length===8&&T.rows[0].time!=="") nt.innerHTML='<span class="bad">CSV header not recognised — check column names, or type the printed sheet below.</span>';
  drawMap($("trkCv").getContext("2d"),1600,1000,g,{key:true});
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
  lines.push("FORECAST — derived from the observed wind-speed trend ("+(g[g.length-1].wind-g[0].wind>0?"intensifying":"weakening"+
    " from "+Math.round(g[0].wind)+" to "+Math.round(g[g.length-1].wind)+" km/h in "+cd*(g.length-1)+" h, Category "+catOf(peak.wind)+" peak at "+peak.time+
    "), pressure change ("+(isNaN(pres[pres.length-1])||isNaN(pres[0])?"":"from "+Math.round(pres[0])+" to "+Math.round(pres[pres.length-1])+" mb")+
    "), and sea surface temperature ("+(ssts.length?""+ssts[0].toFixed(1)+"–"+ssts[ssts.length-1].toFixed(1)+" C":"—")+").");
  lines.push("Model: locally-trained expert neural path model (MLP, "+MODEL.n_in+"-input, trained on NOAA IBTrACS historical tracks, runs fully offline). Predicted "+cd+" h steps:");
  fc.forEach((p,i)=>lines.push("  F"+(i+1)+": "+fmtDMSfull(p.lat,true)+" "+fmtDMSfull(p.lon,false)));
  lines.push("");
  lines.push("RENDER: dark ocean map with 1° graticule, solid observed track (8 markers labelled with time and wind speed, colour-coded by Saffir-Simpson category), dashed yellow forecast line through F1-F4 with a uncertainty cone, category key, title 'Track + AI Forecast'.");
  return lines.join("\\n");
}
function redrawForecast(pre){
  const g=pre||cleanRows();
  const fcCv=$("fcCv"), ctx=fcCv.getContext("2d");
  if(g.length<2){ drawMap(ctx,1600,1000,[],{key:false}); $("fcNote").textContent="needs the 8 points from tab 2"; return; }
  const mp=modelPredict(g);
  const fc=mp||persistPredict(g);
  $("fcNote").innerHTML = mp?'<span class="good">expert MLP model (IBTrACS-trained) generated '+fc.length+' forecast points</span>'
    :'<span class="warn">model weights not embedded — damped-persistence fallback</span> '+fc.length+' points';
  drawMap(ctx,1600,1000,g,{key:true,forecast:fc});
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
