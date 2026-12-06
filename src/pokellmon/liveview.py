"""H5 live view: a read-only local browser page for runs and replays.

The server is standard library only. The runner (or a replay engine) pushes
PNG frames, PCM audio and one JSON event per step. The page renders the game,
audio and the harness panels. Nothing here steps frames, snapshots or writes
memory; the emulator is only read through the runner's frame hook.
"""

from __future__ import annotations

import base64
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

INDEX = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>pokellmon live</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&family=Pixelify+Sans:wght@400;500;600;700&family=Silkscreen:wght@400;700&display=swap">
<style>
:root{--bg:#1d1b2f;--cream:#fbf6e4;--ink:#2a2440;--muted:#6b6385;--red:#e0483e;--gold:#f2c14e;--green:#58b04a;--blue:#4aa3df;--lilac:#b79cf0;--ring:#e2d6b0;--dim:#b9b0d6}
*{box-sizing:border-box}
html,body{margin:0;width:100%;height:100%;overflow:hidden;background:radial-gradient(#2c2848 1.5px,transparent 2px) 0 0/16px 16px,#1d1b2f;color:var(--ink);font-family:'Pixelify Sans',system-ui,sans-serif}
@keyframes pkblink{0%,49%{opacity:1}50%,100%{opacity:0}}
@keyframes pkbob{0%,100%{transform:translateY(0)}50%{transform:translateY(-4px)}}
.pk-blink{animation:pkblink 1s steps(1) infinite}.pk-bob{animation:pkbob 1.2s ease-in-out infinite}
.panel{position:relative;background:var(--cream);border:4px solid var(--ink);border-radius:10px;box-shadow:inset 0 0 0 3px var(--cream),inset 0 0 0 5px var(--ring),0 5px 0 #0a0914}
.tab{position:absolute;top:-16px;left:16px;border:3px solid var(--ink);border-radius:6px;padding:2px 10px;font-family:Silkscreen,monospace;font-size:13px;letter-spacing:1px}
.tab.red{background:var(--red);color:#fff}.tab.gold{background:var(--gold);color:var(--ink)}.tab.green{background:var(--green);color:var(--ink)}
.tab.blue{background:var(--blue);color:var(--ink)}.tab.lilac{background:var(--lilac);color:var(--ink)}
.chip{font-family:Silkscreen,monospace;border:2px solid var(--ink);border-radius:4px;padding:1px 6px;font-size:11px}
.btn{font-family:Silkscreen,monospace;font-size:11px;background:#232b36;color:var(--cream);border:2px solid var(--ink);border-radius:4px;padding:2px 7px;cursor:pointer}
.btn:hover{background:#3b3660}
pre{margin:0;white-space:pre-wrap;word-break:break-word}
#app{position:relative;width:1920px;height:1080px;overflow:hidden}
#stage{position:absolute;left:50%;top:50%;width:1920px;height:1080px;transform-origin:center center;transform:translate(-50%,-50%) scale(1)}
/* top bar */
#top{position:absolute;left:24px;top:0;width:1872px;height:64px;display:flex;align-items:center;gap:14px}
#logo{font-weight:700;font-size:38px;color:var(--cream);letter-spacing:1px;text-shadow:3px 3px 0 #0a0914}
#logo span{color:var(--gold)}
#live{display:flex;align-items:center;gap:8px;background:var(--red);border:3px solid #0a0914;border-radius:6px;padding:4px 10px;font-family:Silkscreen,monospace;font-size:15px;color:#fff;box-shadow:0 3px 0 #0a0914}
#live.replay{background:var(--blue);color:var(--ink)}#live.finished{background:#6b6385}
#live .dot{width:10px;height:10px;background:#fff;border-radius:50%;display:block}
#chips{display:flex;gap:8px;margin-left:6px}
#chips .c{font-family:Silkscreen,monospace;font-size:13px;color:var(--cream);border:2px solid #4a4470;background:#262340;border-radius:6px;padding:5px 10px}
#spacer{flex:1}
#counters{display:flex;gap:22px;align-items:flex-end}
#counters .m{display:flex;flex-direction:column;align-items:flex-end}
#counters .k{font-family:Silkscreen,monospace;font-size:11px;color:var(--dim)}
#counters .v{font-size:26px;font-weight:600;color:var(--cream);line-height:1}
#counters .v.bad{color:#ff8a80}#counters .v.gold{color:var(--gold)}
#audioChip{font-family:Silkscreen,monospace;font-size:12px;color:var(--cream);border:2px solid #4a4470;background:#262340;border-radius:6px;padding:6px 10px;cursor:pointer;margin-left:6px}
/* feed */
#bezel{position:absolute;left:24px;top:76px;width:744px;height:504px;background:#0a0914;border:4px solid #3b3660;border-radius:14px;padding:8px;box-shadow:0 8px 0 #0a0914}
#feed{position:relative;width:720px;height:480px;overflow:hidden;border-radius:4px;background:#000}
#screen{width:720px;height:480px;image-rendering:pixelated;display:block}
.scan{position:absolute;inset:0;background:repeating-linear-gradient(to bottom,rgba(10,9,20,.06) 0 2px,transparent 2px 5px);pointer-events:none}
#feedInfo,#feedPacing{position:absolute;top:18px;font-family:Silkscreen,monospace;font-size:13px;color:var(--cream);background:rgba(10,9,20,.82);border:2px solid var(--cream);border-radius:6px;padding:5px 10px}
#feedInfo{left:18px}#feedPacing{right:18px}
#runOverlay,#thinkingOverlay{position:absolute;left:50%;bottom:22px;transform:translateX(-50%);display:none}
#runOverlay{align-items:center;gap:12px;background:rgba(10,9,20,.86);border:3px solid var(--gold);border-radius:8px;padding:8px 16px;color:var(--cream)}
#runOverlay .label{font-family:Silkscreen,monospace;font-size:13px;color:var(--gold)}
#runOverlay .call{font-family:'JetBrains Mono',monospace;font-size:18px;font-weight:600}
#runOverlay .bar{width:160px;height:12px;border:2px solid var(--cream);border-radius:3px;background:var(--ink);overflow:hidden}
#runOverlay .bar div{height:100%;background:var(--gold);width:0}
#runOverlay .frames{font-family:Silkscreen,monospace;font-size:12px}
#thinkingOverlay{align-items:center;gap:14px;background:var(--cream);border:4px solid var(--ink);border-radius:10px;box-shadow:inset 0 0 0 3px var(--cream),inset 0 0 0 5px var(--ring),0 5px 0 #0a0914;padding:12px 22px}
#thinkingOverlay .big{font-size:26px;font-weight:700}
#thinkingOverlay .sub{font-family:Silkscreen,monospace;font-size:13px;color:var(--muted)}
/* monitor panels: for the person watching, never shown to the model */
#planner{position:absolute;left:792px;top:90px;width:456px;height:500px;padding:22px 16px 10px;display:flex;flex-direction:column;gap:6px}
#choices{position:absolute;left:792px;top:614px;width:456px;height:284px;padding:22px 16px 10px;display:flex;flex-direction:column;gap:4px}
#health{position:absolute;left:24px;top:604px;width:744px;height:126px;padding:22px 16px 8px;display:flex;flex-direction:column;gap:6px}
#clues{position:absolute;left:24px;top:754px;width:744px;height:144px;padding:22px 16px 8px}
.mk{font-family:Silkscreen,monospace;font-size:10px;color:var(--muted);letter-spacing:1px}
.mono{font-family:'JetBrains Mono',monospace;font-size:11.5px;line-height:1.3;color:var(--ink);white-space:pre-wrap;word-break:break-word;overflow:auto}
#planner .mk{flex:0 0 auto}
#objText{font-size:14px;font-weight:700;line-height:1.25;flex:0 0 auto}
#plansText{flex:1 1 0;min-height:70px;overflow:auto;background:#eef6ff;border:2px solid var(--ring);border-radius:4px;padding:4px}
#notesText{flex:0 0 auto;max-height:70px;overflow:auto;background:#fffbe6;border:2px solid var(--ring);border-radius:4px;padding:4px}
#thinkText{flex:0 0 auto;height:58px;overflow:auto;background:#fff;border:2px solid var(--ring);border-radius:4px;padding:5px}
#refusalList{flex:0 0 auto;max-height:44px;overflow:auto;background:#fff1ef;border:2px solid #f2b8b0;border-radius:4px;padding:4px 5px}
#checklistText{flex:1;min-height:0;background:#fff;border:2px solid var(--ring);border-radius:4px;padding:5px}
#notDoneText{max-height:44px;font-size:11px;color:#4a4466}
#measureRow{display:flex;gap:6px;flex-wrap:wrap}
.ms{font-family:Silkscreen,monospace;font-size:10px;background:var(--ink);color:var(--cream);border-radius:4px;padding:3px 7px}
.ms.warn{background:var(--red);color:#fff}
#alertRow{font-size:13px;font-weight:700;color:var(--red);min-height:16px;max-height:34px;overflow:hidden}
#cluesText{height:110px}
/* right column */
#right{position:absolute;left:1272px;top:90px;width:624px;height:966px;display:flex;flex-direction:column;gap:24px}
#now{height:150px;padding:22px 20px 14px;display:flex;gap:18px;align-items:center}
#nowIcon{width:76px;height:76px;flex-shrink:0;background:var(--ink);border-radius:10px;display:grid;grid-template-columns:repeat(8,7px);grid-auto-rows:7px;padding:4px;gap:2px}
#nowIcon i{width:7px;height:7px;background:var(--gold);display:block}
#nowBody{display:flex;flex-direction:column;gap:6px;min-width:0;flex:1}
#nowStep{font-family:Silkscreen,monospace;font-size:12px;color:var(--muted)}
#nowCallRow{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
#nowCall{font-family:'JetBrains Mono',monospace;font-size:28px;font-weight:700}
#nowResult{font-family:'JetBrains Mono',monospace;font-size:13px;color:var(--muted);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;max-width:520px}
#goal{height:292px;padding:22px 20px 14px;display:flex;flex-direction:column;gap:10px}
#replan{position:absolute;top:12px;right:18px;font-family:Silkscreen,monospace;font-size:11px;color:var(--muted)}
.rowline{display:flex;align-items:baseline;gap:10px}
.rowline .k{font-family:Silkscreen,monospace;font-size:11px;color:var(--muted);width:74px;flex-shrink:0}
#goalText{font-size:22px;font-weight:700}#strategyText{font-size:16px;line-height:1.3}
#subgoals{display:flex;flex-direction:column;gap:4px;margin-top:2px;overflow:hidden}
.sg{display:flex;align-items:center;gap:10px;border-radius:6px;padding:3px 6px}
.sg.now{background:#fff0c2}
.sg .ic{width:20px;height:20px;flex-shrink:0;border:3px solid var(--ink);border-radius:4px;display:flex;align-items:center;justify-content:center;font-size:12px;font-weight:700}
.sg .ch{font-family:'JetBrains Mono',monospace;font-size:14px;font-weight:600}
.sg .tx{font-size:15px;color:#4a4466;flex:1;overflow:hidden;white-space:nowrap;text-overflow:ellipsis}
.sg .tg{font-family:Silkscreen,monospace;font-size:10px;border:2px solid var(--ink);border-radius:4px;padding:0 5px}
#stepRow{display:flex;align-items:center;gap:10px;margin-top:auto}
#stepRow .k{font-family:Silkscreen,monospace;font-size:11px;color:var(--muted);width:74px;flex-shrink:0}
#stepChips{display:flex;gap:6px}
.stepc{width:30px;height:18px;border:3px solid var(--ink);border-radius:4px;background:var(--cream)}
#stepNow{font-size:15px;color:#4a4466;overflow:hidden;white-space:nowrap;text-overflow:ellipsis}
#party{height:140px;padding:22px 20px 14px;display:flex;flex-direction:column;gap:10px}
#partyTop{display:flex;align-items:center;gap:14px}
#partyName{font-size:24px;font-weight:700}#partyLevel{font-family:Silkscreen,monospace;font-size:13px}
#hpWrap{display:flex;align-items:center;gap:6px;flex:1}
#hpWrap .k{font-family:Silkscreen,monospace;font-size:11px;background:var(--ink);color:var(--gold);border-radius:3px;padding:1px 5px}
#hpBar{flex:1;height:14px;border:3px solid var(--ink);border-radius:5px;background:#4a4466;overflow:hidden}
#hpFill{height:100%;background:linear-gradient(to bottom,#7ee08a 0 35%,#3fbf5f 35%);width:0}
#hpText{font-family:'JetBrains Mono',monospace;font-size:15px;font-weight:600}
#partyBottom{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.move{display:flex;gap:6px;align-items:baseline;border:2px solid var(--ink);border-radius:5px;padding:2px 8px;background:#fff}
.move .n{font-size:14px;font-weight:600}.move .pp{font-family:'JetBrains Mono',monospace;font-size:12px;color:var(--muted)}
#badges{display:flex;gap:4px;margin-left:auto}
.badge{width:14px;height:14px;border:2px dashed #8a83a3;border-radius:50%}
.badge.on{border:2px solid var(--ink);background:var(--green)}
#textRead{height:112px;padding:22px 20px 12px}
#textMeta{position:absolute;top:12px;right:18px;font-family:Silkscreen,monospace;font-size:11px;color:var(--muted)}
#textBody{font-size:21px;line-height:1.3;white-space:pre-line;max-height:64px;overflow:hidden}
#calls{flex:1;padding:20px 20px 12px;display:flex;flex-direction:column;gap:3px;overflow:hidden}
.call{display:flex;align-items:center;gap:10px;height:27px;border-bottom:2px dotted var(--ring)}
.call .st{font-family:Silkscreen,monospace;font-size:11px;color:var(--muted);width:44px}
.call .ca{font-family:'JetBrains Mono',monospace;font-size:15px;font-weight:600;flex:1;overflow:hidden;white-space:nowrap;text-overflow:ellipsis}
.call .no{font-size:14px;color:#4a4466;max-width:180px;overflow:hidden;white-space:nowrap;text-overflow:ellipsis}
.call .chip{width:96px;text-align:center;padding:1px 0;font-size:10px;background:var(--green)}
/* bottom */
#journey{position:absolute;left:24px;top:922px;width:820px;height:134px;padding:18px 16px 8px}
#journeyInner{position:relative;width:780px;height:96px}
#line{position:absolute;left:26px;top:29px;width:728px;height:4px;background:repeating-linear-gradient(to right,#8a83a3 0 8px,transparent 8px 14px)}
#progressLine{position:absolute;left:26px;top:28px;height:6px;background:var(--green);border-top:1px solid var(--ink);border-bottom:1px solid var(--ink);width:0}
#stops{position:relative;display:flex;justify-content:space-between}
.stop{width:52px;display:flex;flex-direction:column;align-items:center;gap:3px}
.stop .h{height:14px;display:flex;align-items:center;font-family:Silkscreen,monospace;font-size:10px;background:var(--ink);color:var(--gold);border-radius:3px;padding:0 4px;line-height:14px}
.stop .dot{width:26px;height:26px;border:3px dashed var(--ink);border-radius:50%;background:var(--cream);display:flex;align-items:center;justify-content:center;font-size:13px;font-weight:700}
.stop.done .dot{border-style:solid;background:var(--green)}.stop.now .dot{border-style:solid;background:var(--gold)}
.stop .l{font-family:Silkscreen,monospace;font-size:10px;line-height:1.15;text-align:center;color:var(--muted)}
.stop.done .l,.stop.now .l{color:var(--ink)}
#mapMem{position:absolute;left:868px;top:922px;width:380px;height:134px;padding:20px 16px 10px;display:flex;gap:14px}
#mini{display:grid;grid-template-columns:repeat(24,8px);grid-auto-rows:8px;gap:1px;padding:3px;background:var(--ink);border-radius:4px;align-self:flex-start}
#mini i{width:8px;height:8px;display:block;background:#3b3660}
#legend{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:4px 8px;align-content:start;font-family:Silkscreen,monospace;font-size:10px;color:var(--ink)}
#legend div{display:flex;align-items:center;gap:4px}#legend i{width:9px;height:9px;border:1px solid var(--ink);display:block}
/* overlays */
#promptOverlay{position:absolute;left:1272px;top:90px;width:624px;height:966px;display:none;z-index:40;padding:24px 20px 16px;overflow:auto}
#promptOverlay h3{font-family:Silkscreen,monospace;font-size:13px;letter-spacing:1px;margin:8px 0 4px}
#promptOverlay pre{font-family:'JetBrains Mono',monospace;font-size:11px;background:#fff;border:2px solid var(--ring);border-radius:4px;padding:6px;max-height:300px;overflow:auto}
#debugOverlay{position:absolute;left:24px;top:76px;width:1224px;height:824px;display:none;z-index:41;padding:28px 24px 20px;overflow:auto}
#debugOverlay pre{font-family:'JetBrains Mono',monospace;font-size:12px;background:#fff;border:2px solid var(--ring);border-radius:4px;padding:10px;max-height:720px;overflow:auto}
#replaybar{position:absolute;left:50%;bottom:10px;transform:translateX(-50%);width:696px;display:none;flex-wrap:wrap;align-items:center;gap:6px;background:var(--cream);border:4px solid var(--ink);border-radius:8px;box-shadow:0 4px 0 #0a0914;padding:6px 10px;z-index:5}
#replaybar input[type=range]{flex:1;min-width:200px}
#replaybar .lbl{font-family:Silkscreen,monospace;font-size:11px;color:var(--muted)}
#filters{display:flex;gap:4px}
</style></head><body><div id="stage"><div id="app">
<div id="top"><div id="logo">poke<span>llm</span>on</div>
<div id="live"><span class="dot pk-blink"></span><span id="liveText">LIVE</span></div>
<div id="chips"><div class="c" id="chipModel">SCRIPTED</div><div class="c" id="chipLevel">HARNESS H5</div><div class="c" id="chipSeed">SEED 0</div><div class="c" id="chipPrompt">PROMPT 0.3-PROVISIONAL</div></div>
<div id="spacer"></div>
<div id="counters">
<div class="m"><span class="k">STEP</span><span class="v" id="cStep">0</span></div>
<div class="m"><span class="k">MODEL CALLS</span><span class="v" id="cCalls">0</span></div>
<div class="m"><span class="k">TOKENS</span><span class="v" id="cTokens">0</span></div>
<div class="m"><span class="k">AVG THINK</span><span class="v" id="cThink">0.0s</span></div>
<div class="m"><span class="k">INVALID</span><span class="v bad" id="cInvalid">0</span></div>
<div class="m"><span class="k" id="costLabel">EST COST</span><span class="v" id="cCost">$0.00</span></div>
<div class="m"><span class="k">RUN TIME</span><span class="v gold" id="cRuntime">00:00:00</span></div>
</div>
<button class="btn" id="audioChip">SOUND OFF</button>
<button class="btn" id="promptBtn">PROMPT</button>
<button class="btn" id="debugBtn">DEBUG</button>
</div>
<div id="bezel"><div id="feed"><canvas id="screen" width="240" height="160"></canvas><div class="scan"></div>
<div id="feedInfo">-</div><div id="feedPacing">1× · 60 FPS · FRAME -</div>
<div id="runOverlay"><span class="label">RUNNING</span><span class="call" id="runCall">-</span><div class="bar"><div id="runProgress"></div></div><span class="frames" id="runFrames">-</span></div>
<div id="thinkingOverlay"><span class="big">QWEN IS THINKING<span class="pk-blink">…</span></span><span class="sub" id="thinkSub">GAME RUNNING · 0.0s</span></div>
<div id="replaybar"><button class="btn" id="playBtn">PLAY</button><button class="btn" id="prevBtn">-1</button><button class="btn" id="nextBtn">+1</button><input id="slider" type="range" min="0" max="0" value="0"><span class="lbl" id="sliderLabel">STEP -</span><div id="filters"></div></div>
</div></div>
<div class="panel" id="planner"><div class="tab gold" id="plannerTab">PLANNER</div><div class="mk">OBJECTIVE</div><div id="objText">-</div><div class="mk" id="plansLabel">YOUR LAST PLANS · WHAT THE PLANNER SEES</div><pre class="mono" id="plansText">none yet</pre><div class="mk" id="notesLabel">NOTES · THE MODEL'S OWN</div><pre class="mono" id="notesText">none yet</pre><div class="mk" id="thinkLabel">LAST PLANNER REPLY</div><pre class="mono" id="thinkText">-</pre><div class="mk" id="refusalLabel">REFUSALS</div><pre class="mono" id="refusalList">none</pre></div>
<div class="panel" id="choices"><div class="tab blue">CHOICES THE MODEL SEES</div><pre class="mono" id="checklistText">-</pre><pre class="mono" id="notDoneText"></pre></div>
<div class="panel" id="health"><div class="tab red">LOOP &amp; HARNESS HEALTH</div><div id="alertRow"></div><div id="measureRow"></div></div>
<div class="panel" id="clues"><div class="tab lilac" id="cluesTab">CLUES</div><pre class="mono" id="cluesText">-</pre></div>
<div id="right">
<div class="panel" id="now"><div class="tab red">NOW</div><div id="nowIcon"></div><div id="nowBody"><div id="nowStep">STEP 0 · START</div><div id="nowCallRow"><span id="nowCall">-</span><span class="chip" id="nowTag">WAIT</span></div><div id="nowResult">-</div></div></div>
<div class="panel" id="goal"><div class="tab gold">GOAL &amp; TARGET</div><div id="replan">START</div><div class="rowline"><span class="k">GOAL</span><span id="goalText">Earn your first gym badge.</span></div><div class="rowline"><span class="k">TARGET</span><span id="strategyText"></span></div><div class="rowline"><span class="k">INTENT</span><span id="intentText"></span></div><div id="subgoals"></div><div id="stepRow" style="display:none"></div></div>
<div class="panel" id="party"><div class="tab green">PARTY</div><div id="partyTop"><span id="partyName">none</span><span id="partyLevel">-</span><div id="hpWrap"><span class="k">HP</span><div id="hpBar"><div id="hpFill"></div></div><span id="hpText">-</span></div></div><div id="partyBottom"><div id="moves" style="display:flex;gap:8px;flex-wrap:wrap"></div><div id="badges"></div></div></div>
<div class="panel" id="textRead"><div class="tab blue">TEXT READ</div><div id="textMeta"></div><div id="textBody"></div></div>
<div class="panel" id="calls"><div class="tab lilac">LAST CALLS</div><div id="callList"></div></div>
</div>
<div class="panel" id="journey"><div class="tab gold" id="journeyTab">JOURNEY · C0 OF C14</div><div id="journeyInner"><div id="line"></div><div id="progressLine"></div><div id="stops"></div></div></div>
<div class="panel" id="mapMem"><div class="tab blue" id="mapTab">MAP MEMORY · 0% SEEN</div><div id="mini"></div><div id="legend"></div></div>
<div class="panel" id="promptOverlay"><div class="tab gold">PROMPT &amp; RAW</div><h3>PROMPT THE MODEL SAW</h3><pre id="promptText"></pre><h3>RAW OUTPUT</h3><pre id="rawText"></pre><h3>PLANNER TRIGGERS</h3><pre id="triggerText"></pre><h3>JOURNAL RETRIEVED</h3><pre id="journalText"></pre></div>
<div class="panel" id="debugOverlay"><div class="tab red">DEBUG, NOT SHOWN TO THE MODEL</div><pre id="debugText"></pre></div>
<pre id="telemetry" style="display:none"></pre>
</div></div>
<script>
const $=id=>document.getElementById(id);
function fit(){const s=Math.min(1,window.innerWidth/1920,window.innerHeight/1080);$('stage').style.transform='translate(-50%,-50%) scale('+s+')';window.__fit={scale:s,width:window.innerWidth,height:window.innerHeight};}
window.addEventListener('resize',fit);
const canvas=$('screen'),ctx=canvas.getContext('2d');
let latest=null,displayed=0,received=0,dropped=0,lastFrame=-1,busy=false,pending=null;
let statAt=performance.now(),statDisplayed=0,fps=0;
let audioCtx=null,nextTime=0,audioOn=false,audioChunks=0,audioDrops=0,underruns=0;
let replayInfo=null,playing=false,currentEvent=null,status={},meta={};
const frameQueue=[];const AUDIO_LEAD=80,VIDEO_DELAY=80;
const STOPS=['BED','DOWN STAIRS','OUT SIDE','LAB','STARTER','RIVAL','LEAVE LAB','ROUTE 1','VIRIDIAN','HEAL','FOREST','ROUTE 2','PEWTER','GYM','BADGE'];
const HSTOP={4:'H1',5:'H2',8:'H3',12:'H4',14:'H5'};
const MINI_C={'?':'#3b3660','#':'#2f6b35','.':'#f3e9c6','G':'#5aa845','W':'#4aa3df','I':'#9ad7ff','P':'#e0483e','D':'#f2c14e','N':'#4aa3df','S':'#b79cf0'};
function esc(s){return String(s==null?'':s).replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));}
function fmt(n){if(n>=1e6)return (n/1e6).toFixed(1)+'M';if(n>=1e3)return (n/1e3).toFixed(1)+'K';return String(n);}
function timeStr(s){s=Math.max(0,Math.floor(s));const h=String(Math.floor(s/3600)).padStart(2,'0'),m=String(Math.floor(s%3600/60)).padStart(2,'0'),x=String(s%60).padStart(2,'0');return h+':'+m+':'+x;}
function onFrame(d){received++;frameQueue.push({d,at:performance.now()});if(frameQueue.length>12){frameQueue.shift();dropped++;}}
setInterval(()=>{const now=performance.now();let item=null;while(frameQueue.length&&frameQueue[0].at+VIDEO_DELAY<=now){if(item)dropped++;item=frameQueue.shift();}if(item)draw(item.d);},8);
function draw(d){if(busy){pending=d;return;}if(d.frame<=lastFrame&&lastFrame>=0)return;if(d.frame>lastFrame+1&&lastFrame>=0)dropped+=d.frame-lastFrame-1;lastFrame=d.frame;busy=true;const img=new Image();img.onload=()=>{ctx.drawImage(img,0,0);busy=false;displayed++;if(pending){const n=pending;pending=null;draw(n);}};img.onerror=()=>{busy=false;if(pending){const n=pending;pending=null;draw(n);}};img.src='data:image/png;base64,'+d.png;}
setInterval(()=>{const now=performance.now();fps=Math.round((displayed-statDisplayed)*1000/Math.max(1,now-statAt));statAt=now;statDisplayed=displayed;$('feedPacing').textContent='1× · '+fps+' FPS · FRAME '+(lastFrame>=0?lastFrame.toLocaleString():'-');},1000);
setInterval(report,1000);
function report(){const t={fps,displayed,received,dropped,baseLatency:audioCtx?audioCtx.baseLatency:0,outputLatency:audioCtx&&audioCtx.outputLatency?audioCtx.outputLatency:0,audioLead:AUDIO_LEAD/1000,videoDelay:VIDEO_DELAY/1000,avOffsetMs:AUDIO_LEAD-VIDEO_DELAY,audioChunks,audioDrops,underruns,ctxState:audioCtx?audioCtx.state:'off'};window.__stats=t;const tel=$('telemetry');if(tel)tel.textContent=JSON.stringify(t);fetch('/telemetry',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(t)}).catch(()=>{});fetch('/status').then(r=>r.json()).then(s=>{status=s.status||{};meta=s.meta||{};t.server_frames=s.stats?s.stats.frames:0;t.server_audio=s.stats?s.stats.audio_chunks:0;t.late_frames=s.stats?s.stats.late_frames:0;if(tel)tel.textContent=JSON.stringify(t);updateStatus();}).catch(()=>{});}
function updateStatus(){
  const live=$('live'),txt=$('liveText');const state=status.state||'running';
  live.className=state==='finished'?'finished':(replayInfo?'replay':'');
  txt.textContent=state==='finished'?'FINISHED':(replayInfo?'REPLAY':(state==='running'?'LIVE':'WAIT'));
  const th=status.thinking;const sub=$('thinkSub');
  $('thinkingOverlay').style.display=th?'flex':'none';$('runOverlay').style.display=(!th&&currentEvent&&!replayInfo)?'flex':'none';
  if(replayInfo){
    if(status.playing!==undefined){playing=!!status.playing;$('playBtn').textContent=playing?'PAUSE':'PLAY';}
    if(status.error){txt.textContent='REPLAY ERROR';live.className='finished';}
  }
  if(th)sub.textContent='GAME RUNNING · '+Math.max(0,(Date.now()-status.thinking_since*1000)/1000).toFixed(1)+'s';
  if(meta.model)$('chipModel').textContent=String(meta.model).toUpperCase();
  if(meta.policy)$('chipLevel').textContent=String(meta.policy).toUpperCase()+' · L2';
  if(meta.seed!=null)$('chipSeed').textContent='SEED '+meta.seed+(currentEvent&&currentEvent.monitor&&currentEvent.monitor.batch?' · BATCH '+currentEvent.monitor.batch:'');
  if(meta.prompt_version)$('chipPrompt').textContent='PROMPT '+String(meta.prompt_version).toUpperCase();
  const rt=(currentEvent&&currentEvent.run_seconds)||(status.stats?performance.now()/1000:0);
  $('cRuntime').textContent=timeStr(currentEvent&&currentEvent.run_seconds||0);
}
function renderEvent(ev){
  currentEvent=ev;status=status||{};
  $('cStep').textContent=(ev.step||0).toLocaleString();
  const c=ev.counters||{};
  $('cCalls').textContent=fmt(c.model_calls||0);$('cTokens').textContent=fmt((c.tokens_in||0)+(c.tokens_out||0));
  $('cThink').textContent=((c.avg_think_ms||0)/1000).toFixed(1)+'s';$('cInvalid').textContent=(c.invalid_calls!=null?c.invalid_calls:(c.errors||0));
  $('cCost').textContent='$'+Number(c.cost||0).toFixed(2);$('cRuntime').textContent=timeStr(ev.run_seconds||0);
  $('feedInfo').textContent=(ev.map||'-')+' · ('+(ev.position||[]).join(', ')+') · '+String(ev.situation||'').toUpperCase();
  $('nowStep').textContent='STEP '+(ev.step||0).toLocaleString()+' · '+String(ev.situation||'').toUpperCase()+' · '+(ev.map||'');
  $('nowCall').textContent=ev.call||'-';
  const res=ev.result||'';const tag=$('nowTag');
  tag.textContent=res.startsWith('error:')?'ERROR':res.startsWith('interrupted')?'INTERRUPTED':res.startsWith('ok')?'OK':'INFO';
  tag.style.background=res.startsWith('error:')?'var(--red)':res.startsWith('interrupted')?'var(--blue)':res.startsWith('ok')?'var(--green)':'var(--gold)';
  $('nowResult').textContent=res+' · '+(ev.idle_frames?'game ran '+ev.idle_frames+' frames · ':'')+((ev.counters?.latency_ms||0).toFixed(0))+'ms total';
  $('runCall').textContent=ev.call||'-';$('runFrames').textContent=(ev.idle_frames||0)+' frames';
  $('runProgress').style.width=Math.min(100,((ev.step||0)%20)*5)+'%';
  $('goalText').textContent=ev.goal||'';
  const tg=ev.target||null;
  $('strategyText').textContent=tg?(String(tg.label||'')+' · '+String(tg.kind||'')+(tg.tile?(' ('+tg.tile[0]+','+tg.tile[1]+')'):'')+' · '+String(tg.state||'open')):(ev.plan_note==='NO PLAN ADOPTED'?'No target — the planner reply was rejected.':(ev.plan_note==='NO PLAN'?'No target yet.':''));
  $('intentText').textContent=ev.intent||'';
  const pt=ev.planner_trigger?('PLANNER: '+String(ev.planner_trigger).toUpperCase()):'NO REPLAN';
  $('replan').textContent=pt+' · STEP '+(ev.step||0)+(ev.plan_note?' · '+ev.plan_note:'');
  renderHistory(ev.target_history||[],ev.plan_note);renderParty(ev.party||[]);renderText(ev);renderCalls(ev);
  renderCheckpoints(ev.checkpoints||{});renderMap(ev);renderNowIcon(ev);window.__lastEvent=ev;
  if(replayInfo&&ev.step!=null){const last=Math.max(0,(replayInfo.steps||1)-1);$('slider').max=last;$('slider').value=Math.min(ev.step,last);$('sliderLabel').textContent='STEP '+ev.step+' / '+last;}
  if(replayInfo&&ev.playing!==undefined){playing=!!ev.playing;$('playBtn').textContent=playing?'PAUSE':'PLAY';}
  $('promptText').textContent=ev.prompt||'';$('rawText').textContent=ev.raw||'';$('debugText').textContent=JSON.stringify(ev.debug||{},null,2);
  const hist=(ev.planner_history||[]).map(h=>'STEP '+h.step+' · '+String(h.trigger||'').toUpperCase()+(h.strategy?' · PROPOSED: '+h.strategy:'')+(h.rejected?' · REJECTED: '+h.rejected:' · ADOPTED')+(h.reasons&&h.reasons.length?' · '+h.reasons.join('; '):'')).join('\n');
  $('triggerText').textContent=hist||'none';$('journalText').textContent=(ev.journal||[]).join('\n\n');
  renderMonitor(ev.monitor||null,c);
  updateStatus();
}
function renderMonitor(m,c){
  if(!m)return;
  $('objText').textContent=m.objective||'none set yet'
  const log=m.planner_log||[];const last=log[log.length-1];
  $('thinkLabel').textContent=last?('LAST PLANNER REPLY · STEP '+last.step+' · '+String(last.trigger||'').toUpperCase()+(last.refused?' · REFUSED':' · ACCEPTED')):'LAST PLANNER REPLY';
  $('thinkText').textContent=last?last.raw:'-';$('thinkText').scrollTop=1e6;
  const ms=m.measures||{};
  $('plannerTab').textContent='PLANNER · '+(ms.planner_calls||0)+' CALLS · '+Math.round((ms.refusal_rate||0)*100)+'% REFUSED';
  const refs=(m.refusals||[]).slice().reverse();
  $('refusalLabel').textContent='REFUSALS'+(ms.refusal_streak?' · '+ms.refusal_streak+' IN A ROW':'');
  $('refusalList').textContent=refs.length?refs.map(r=>r.step+'  '+r.reply+'\n    '+r.reason.replace(/ Valid targets now:.*/,'')).join('\n'):'none';
  const sec=m.sections||{};
  $('checklistText').textContent=sec.CHECKLIST||'-';
  const notes=(sec.NOTES||'').trim();const nn=notes&&notes!=='- none yet'?notes.split('\n').length:0;
  const plans=(sec['YOUR LAST PLANS']||'').trim();$('plansText').textContent=plans&&plans!=='- none yet'?plans:'none yet';$('plansText').scrollTop=1e6;
  $('notesLabel').textContent='NOTES · THE MODEL\'S OWN · '+nn+' OF 10';$('notesText').textContent=nn?notes:'none yet';$('notesText').scrollTop=1e6;
  const known=(sec.KNOWN||'').split('\n').filter(l=>l.startsWith('Not done on other maps')||l.startsWith('Tried and failed'));
  $('notDoneText').textContent=known.join('\n');
  const clues=(sec.CLUES||'').trim();const n=(clues.match(/^C\d+ /gm)||[]).length;
  $('cluesTab').textContent='CLUES · '+n;$('cluesText').textContent=clues||'none yet';$('cluesText').scrollTop=1e6;
  const h=m.health||{};const chip=(k,v,warn)=>'<span class="ms'+(warn?' warn':'')+'">'+esc(k)+' '+esc(v)+'</span>';
  let row=chip('ON MAP',ms.map_steps||0,(ms.map_steps||0)>=60)+chip('NO NEW TEXT',ms.quiet_steps||0,(ms.quiet_steps||0)>=40)+chip('BACK-FORTH',ms.back_forth||0,false)+chip('RE-READS',ms.rereads||0,false)+chip('TILES STOOD',ms.tiles_stood||0,false)+chip('MAPS',ms.maps||0,false);
  for(const k in h)row+=chip(k.toUpperCase(),h[k],h[k]>0);
  $('measureRow').innerHTML=row;
  $('alertRow').textContent=(m.alerts||[]).map(a=>'⚠ '+a).join('   ');
  if(m.gpu_cost||m.batch){$('costLabel').textContent='GPU $ (THIS RUN)';$('cCost').textContent='$'+Number(m.gpu_cost||0).toFixed(2);}
}
function renderNowIcon(ev){const el=$('nowIcon');if(!el)return;el.innerHTML='';const text=String(ev.call||'')+String(ev.result||'');let seed=0;for(let i=0;i<text.length;i++)seed=(seed*31+text.charCodeAt(i))%997;const good=String(ev.result||'').startsWith('ok');for(let i=0;i<64;i++){const cell=document.createElement('i');const on=((i*7+seed)%9)<3;cell.style.background=on?(good?'var(--green)':'var(--gold)'):'#3b3660';el.appendChild(cell);}}
function renderHistory(list,note){
  const el=$('subgoals');el.innerHTML='';
  if(!list||!list.length){el.innerHTML='<div style="color:var(--muted)">no target history yet</div>';return;}
  for(const item of list){const d=document.createElement('div');d.textContent=(item.label||'')+'@'+(item.map||'')+' · '+(item.outcome||'')+' · '+(item.calls||0)+' calls';el.appendChild(d);}
}
function renderSubgoals(list,note){
  const el=$('subgoals');el.innerHTML='';let current=false;
  list.forEach(s=>{let icon='',iconBg='var(--cream)',tag='',tagBg='var(--cream)',cls='';
    if(s.advisory){icon='◇';iconBg='#e9e0ff';tag='ADVISORY';tagBg='#e9e0ff';}
    else if(s.done){icon='✓';iconBg='var(--green)';tag='DONE';tagBg='var(--green)';}
    else if(!current){icon='▶';iconBg='var(--gold)';tag='NOW';tagBg='var(--gold)';cls='now';current=true;}
    const row=document.createElement('div');row.className='sg '+cls;
    row.innerHTML='<div class="ic" style="background:'+iconBg+'">'+icon+'</div><span class="ch">'+esc(s.check)+(s.arg!=null?'('+esc(s.arg)+')':'()')+'</span><span class="tx">'+esc(s.text)+'</span>'+(tag?'<span class="tg" style="background:'+tagBg+'">'+tag+'</span>':'');
    el.appendChild(row);});
  if(!list.length)el.innerHTML='<div style="color:var(--muted)">'+(note==='NO PLAN ADOPTED'?'no plan adopted — the planner reply was rejected':(note==='NO PLAN'?'no plan adopted yet':'no plan yet'))+'</div>';
}
function renderSteps(steps){
  const el=$('stepChips');el.innerHTML='';const shown=Math.min(steps.length,10);
  for(let i=0;i<10;i++){const d=document.createElement('div');d.className='stepc';d.style.background=i<shown?'var(--cream)':'#e2d6b0';el.appendChild(d);}
  $('stepCount').textContent='STEPS '+shown+'/10';
  $('stepNow').textContent=steps.length?steps[0]:'advisory';
}
function renderParty(party){
  if(!party.length){$('partyName').textContent='none';$('partyLevel').textContent='-';$('hpText').textContent='-';$('hpFill').style.width='0';$('moves').innerHTML='';$('badges').innerHTML='';return;}
  const m=party[0];$('partyName').textContent=(m.nickname&&m.nickname!==m.name?m.nickname+' ('+m.name+')':m.name);
  $('partyLevel').textContent='Lv'+m.level;const pct=Math.round(100*m.hp/Math.max(1,m.max_hp));
  $('hpFill').style.width=pct+'%';$('hpFill').style.background=pct>50?'linear-gradient(to bottom,#7ee08a 0 35%,#3fbf5f 35%)':pct>20?'linear-gradient(to bottom,#f2c14e 0 35%,#d49b23 35%)':'linear-gradient(to bottom,#ff8a80 0 35%,#e0483e 35%)';
  $('hpText').textContent=m.hp+'/'+m.max_hp;
  const mv=$('moves');mv.innerHTML='';(m.moves||[]).forEach(x=>{const d=document.createElement('div');d.className='move';d.innerHTML='<span class="n">'+esc(x.name)+'</span><span class="pp">'+x.pp+'/'+x.max_pp+'</span>';mv.appendChild(d);});
  const bd=$('badges');bd.innerHTML='';const badges=(currentEvent&&currentEvent.debug&&currentEvent.debug.badges)||[];
  for(let i=0;i<8;i++){const d=document.createElement('div');d.className='badge'+(badges[i]?' on':'');bd.appendChild(d);}
}
function renderText(ev){
  const t=ev.latest_text;if(t){$('textBody').textContent=t.text;$('textMeta').textContent=String(t.source||'').toUpperCase()+' · '+t.map+' · STEP '+t.step;}
  else{$('textBody').textContent='';$('textMeta').textContent='NO TEXT READ';}
}
function renderCalls(ev){
  const el=$('callList');el.innerHTML='';
  const list=(ev.recent||[]).slice(-5).reverse();
  list.forEach(c=>{const res=c.result||'';const chip=res.startsWith('error:')?'ERROR':res.startsWith('interrupted')?'INTERRUPTED':res.startsWith('ok')?'OK':'AUTO';
    const bg=res.startsWith('error:')?'var(--red)':res.startsWith('interrupted')?'var(--blue)':res.startsWith('ok')?'var(--green)':'#8a83a3';
    const row=document.createElement('div');row.className='call';
    row.innerHTML='<span class="st">'+esc(c.step)+'</span><span class="ca">'+esc(c.call)+'</span><span class="no">'+esc(res)+'</span><span class="chip" style="background:'+bg+'">'+chip+'</span>';
    el.appendChild(row);});
  if(!list.length)el.innerHTML='<div style="color:var(--muted)">no calls yet</div>';
}
function renderCheckpoints(cp){
  const el=$('stops');el.innerHTML='';const highest=cp.highest||'-';const hi=highest==='-'?-1:parseInt(highest.slice(1));
  STOPS.forEach((label,i)=>{const done=i<hi,now=i===hi;const d=document.createElement('div');d.className='stop'+(done?' done':now?' now':'');
    d.innerHTML=(HSTOP[i]?'<div class="h">'+HSTOP[i]+'</div>':'<div class="h"></div>')+'<div class="dot">'+(done?'✓':now?'▶':'')+'</div><div class="l">'+label+'</div>';
    el.appendChild(d);});
  const width=hi<0?0:Math.round(728*hi/14);$('progressLine').style.width=width+'px';
  $('journeyTab').textContent='JOURNEY · '+(highest==='-'?'C0':highest)+' OF C14';
  const hs=['H1','H2','H3','H4','H5'].filter(h=>cp[h]);$('journeyTab').textContent+=(hs.length?' · '+hs.join(' '):'');
}
function renderMap(ev){
  const grid=(ev.world_grid||'').split('\n');const rows=[];
  grid.forEach(line=>{const m=line.match(/^\s*\d+\s+(.+)$/);if(m&&m[1].split(/\s+/).filter(Boolean).length>=10)rows.push(m[1].split(/\s+/).filter(Boolean));});
  const el=$('mini');el.innerHTML='';
  rows.slice(0,10).forEach(row=>{const cells=row.slice(0,15);while(cells.length<24)cells.push('?');cells.slice(0,24).forEach(ch=>{const i=document.createElement('i');i.style.background=MINI_C[ch]||'#3b3660';el.appendChild(i);});});
  while(el.children.length<240){const i=document.createElement('i');i.style.background=MINI_C['?'];el.appendChild(i);}
  $('mapTab').textContent='MAP MEMORY · '+(ev.seen_percent||0).toFixed(0)+'% SEEN';
}
function connect(){
  const ev=new EventSource('/events');ev.onmessage=e=>{try{const d=JSON.parse(e.data);if(d.type==='snapshot'){if(d.event)renderEvent(d.event);}else renderEvent(d);}catch(_){}};
  const fr=new EventSource('/frames');fr.onmessage=e=>{try{onFrame(JSON.parse(e.data));}catch(_){}};
}
function startAudio(){try{
  if(audioCtx){audioCtx.resume();return;}
  audioCtx=new (window.AudioContext||window.webkitAudioContext)({sampleRate:48000,latencyHint:'interactive'});audioCtx.resume();
  audioOn=true;nextTime=audioCtx.currentTime+0.25;$('audioChip').textContent='SOUND '+(audioCtx.sampleRate/1000).toFixed(0)+'K';
  const au=new EventSource('/audio');au.onmessage=e=>{try{const d=JSON.parse(e.data);const bin=atob(d.pcm);const bytes=new Uint8Array(bin.length);for(let i=0;i<bin.length;i++)bytes[i]=bin.charCodeAt(i);const pcm=new Int16Array(bytes.buffer);const ch=d.channels||2;const frames=pcm.length/ch;const buf=audioCtx.createBuffer(ch,frames,d.rate||48000);for(let c=0;c<ch;c++){const out=buf.getChannelData(c);for(let i=0;i<frames;i++)out[i]=pcm[i*ch+c]/32768;}const now=audioCtx.currentTime;if(nextTime<now+0.02){nextTime=now+AUDIO_LEAD/1000;underruns++;}const src=audioCtx.createBufferSource();src.buffer=buf;src.connect(audioCtx.destination);src.start(nextTime);nextTime+=buf.duration;audioChunks++;}catch(_){audioDrops++;}};
  au.onerror=()=>{audioDrops++;};
}catch(err){$('audioChip').textContent='SOUND ERR';console.error('audio',err);}}
$('audioChip').onclick=startAudio;
$('promptBtn').onclick=()=>{$('promptOverlay').style.display=$('promptOverlay').style.display==='block'?'none':'block';$('debugOverlay').style.display='none';};
$('debugBtn').onclick=()=>{$('debugOverlay').style.display=$('debugOverlay').style.display==='block'?'none':'block';$('promptOverlay').style.display='none';};
fetch('/replay/info').then(r=>r.ok?r.json():null).then(info=>{
  if(!info||info.live||info.mode!=='replay')return;
  replayInfo=info;$('replaybar').style.display='flex';
  const last=Math.max(0,(info.steps||1)-1);$('slider').max=last;
  const idx=Math.min(last,Number.isFinite(info.index)?info.index:0);
  $('slider').value=idx;$('sliderLabel').textContent='STEP '+idx+' / '+last;
  const f=$('filters');f.innerHTML='';
  [['errors','ERRORS'],['battles','BATTLES'],['checkpoints','CHECKPOINTS']].forEach(([k,label])=>{const b=document.createElement('button');b.className='btn';b.textContent=label;b.title='Jump to the first '+label.toLowerCase();b.onclick=()=>{const arr=info.filters[k]||[];if(arr.length)fetch('/replay/seek?step='+arr[0]).then(r=>r.json()).then(renderEvent);};f.appendChild(b);});
  if(currentEvent&&currentEvent.step!=null){$('slider').value=Math.min(currentEvent.step,last);$('sliderLabel').textContent='STEP '+currentEvent.step+' / '+last;}
  updateStatus();
}).catch(()=>{});
let sliderTimer=0;
$('slider').oninput=e=>{const v=e.target.value;const last=Math.max(0,(replayInfo.steps||1)-1);$('sliderLabel').textContent='STEP '+v+' / '+last;clearTimeout(sliderTimer);sliderTimer=setTimeout(()=>{fetch('/replay/seek?step='+v).then(r=>r.json()).then(renderEvent).catch(()=>{});},120);};
$('playBtn').onclick=()=>{const on=!playing;fetch('/replay/play?on='+(on?1:0)).then(r=>r.json()).then(s=>{playing=!!s.playing;$('playBtn').textContent=playing?'PAUSE':'PLAY';if(s.error)$('liveText').textContent='REPLAY ERROR';}).catch(()=>{});};
$('prevBtn').onclick=()=>{fetch('/replay/step?delta=-1').then(r=>r.json()).then(renderEvent).catch(()=>{});};
$('nextBtn').onclick=()=>{fetch('/replay/step?delta=1').then(r=>r.json()).then(renderEvent).catch(()=>{});};
$('legend').innerHTML=[['YOU','P'],['SEEN','.'],['WALL','#'],['GRASS','G'],['WATER','W'],['EXIT','D'],['NPC','N'],['UNSEEN','?']].map(([l,c])=>'<div><i style="background:'+MINI_C[c]+'"></i>'+l+'</div>').join('');
fit();
connect();
</script></body></html>"""


class LiveView:
    """A read-only local page fed by a runner or a replay control."""

    def __init__(self, host: str = "127.0.0.1", port: int = 0,
                 control=None) -> None:
        self.control = control
        self.condition = threading.Condition()
        self.latest_frame: tuple[int, bytes] | None = None
        self.frame_seq = 0
        self.events: list[dict] = []
        self.audio: list[dict] = []
        self.audio_base = 0
        self.status = {"state": "starting", "thinking": False,
                       "thinking_since": 0.0}
        self.telemetry: dict = {}
        self.meta: dict = {}
        self.stats = {"frames": 0, "audio_chunks": 0, "audio_samples": 0,
                      "late_frames": 0, "started": time.time()}
        self.host = host
        self.server = ThreadingHTTPServer((host, port), self._handler())
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever,
                                       daemon=True)

    @property
    def port(self) -> int:
        return int(self.server.server_address[1])

    def start(self) -> "LiveView":
        self.thread.start()
        return self

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    # -- pushes -----------------------------------------------------------

    def push_frame(self, frame: int, png: bytes) -> None:
        with self.condition:
            self.latest_frame = (frame, png)
            self.frame_seq += 1
            self.stats["frames"] += 1
            self.condition.notify_all()

    def push_audio(self, frame: int, pcm: bytes, rate: int,
                   channels: int = 2) -> None:
        with self.condition:
            self.audio.append({"frame": frame, "rate": rate,
                               "channels": channels,
                               "pcm": base64.b64encode(pcm).decode()})
            self.stats["audio_chunks"] += 1
            self.stats["audio_samples"] += len(pcm) // 2
            if len(self.audio) > 1200:
                drop = len(self.audio) - 1200
                del self.audio[:drop]
                self.audio_base += drop
            self.condition.notify_all()
    def push_event(self, event: dict) -> None:
        with self.condition:
            self.events.append(event)
            if len(self.events) > 5000:
                del self.events[:1000]
            self.condition.notify_all()

    def set_status(self, **values) -> None:
        with self.condition:
            self.status.update(values)
            self.condition.notify_all()

    def set_meta(self, values: dict) -> None:
        with self.condition:
            self.meta.update(values)
            self.condition.notify_all()

    def set_thinking(self, thinking: bool) -> None:
        self.set_status(thinking=thinking,
                        thinking_since=time.time() if thinking else 0.0)

    # -- HTTP -------------------------------------------------------------

    def _handler(self):
        live = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def handle(self):
                try:
                    super().handle()
                except (ConnectionResetError, BrokenPipeError):
                    pass

            def _start(self, content_type: str, status: int = 200) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Access-Control-Allow-Origin", "*")

            def _json(self, data, status: int = 200) -> None:
                body = json.dumps(data).encode()
                self._start("application/json", status)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                parsed = urlparse(self.path)
                path = parsed.path
                if path == "/":
                    body = INDEX.encode()
                    self._start("text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif path == "/favicon.ico":
                    self._start("image/x-icon", 204)
                    self.end_headers()
                elif path == "/status":
                    with live.condition:
                        data = {"status": dict(live.status),
                                "meta": dict(live.meta),
                                "stats": dict(live.stats),
                                "telemetry": dict(live.telemetry),
                                "frame": live.latest_frame[0] if live.latest_frame else None,
                                "events": len(live.events)}
                    self._json(data)
                elif path == "/frames":
                    self._stream_frames()
                elif path == "/events":
                    self._stream_events()
                elif path == "/audio":
                    self._stream_audio()
                elif path.startswith("/replay/"):
                    self._replay(path, parse_qs(parsed.query))
                else:
                    self._start("text/plain", 404)
                    self.send_header("Content-Length", "9")
                    self.end_headers()
                    self.wfile.write(b"not found")

            def do_POST(self) -> None:
                if self.path == "/telemetry":
                    length = int(self.headers.get("Content-Length", "0"))
                    try:
                        data = json.loads(self.rfile.read(length) or b"{}")
                    except ValueError:
                        data = {}
                    with live.condition:
                        live.telemetry.update(data)
                        live.condition.notify_all()
                    self._start("application/json", 204)
                    self.end_headers()
                else:
                    self._start("text/plain", 404)
                    self.send_header("Content-Length", "9")
                    self.end_headers()
                    self.wfile.write(b"not found")

            def _stream_frames(self) -> None:
                self._start("text/event-stream; charset=utf-8")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                last = -1
                try:
                    while True:
                        with live.condition:
                            live.condition.wait(timeout=1.0)
                            frame = live.latest_frame
                            seq = live.frame_seq
                        if frame is None or seq == last:
                            self.wfile.write(b": keepalive\n\n")
                            self.wfile.flush()
                            continue
                        last = seq
                        payload = json.dumps({"frame": frame[0],
                                              "png": base64.b64encode(frame[1]).decode()})
                        self.wfile.write(f"id: {seq}\ndata: {payload}\n\n".encode())
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    return

            def _stream_events(self) -> None:
                self._start("text/event-stream; charset=utf-8")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                with live.condition:
                    latest = live.events[-1] if live.events else None
                    index = len(live.events)
                if latest is not None:
                    self.wfile.write(
                        ("data: " + json.dumps({"type": "snapshot",
                                                 "event": latest}) + "\n\n").encode())
                    self.wfile.flush()
                try:
                    while True:
                        with live.condition:
                            live.condition.wait(timeout=1.0)
                            batch = live.events[index:]
                            index = len(live.events)
                        if not batch:
                            self.wfile.write(b": keepalive\n\n")
                            self.wfile.flush()
                            continue
                        for event in batch:
                            self.wfile.write(
                                ("data: " + json.dumps(event) + "\n\n").encode())
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    return

            def _stream_audio(self) -> None:
                self._start("text/event-stream; charset=utf-8")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                index = live.audio_base
                try:
                    while True:
                        with live.condition:
                            live.condition.wait(timeout=1.0)
                            start = max(index, live.audio_base)
                            batch = live.audio[start - live.audio_base:]
                            index = live.audio_base + len(live.audio)
                        if not batch:
                            self.wfile.write(b": keepalive\n\n")
                            self.wfile.flush()
                            continue
                        for chunk in batch:
                            self.wfile.write(
                                ("data: " + json.dumps(chunk) + "\n\n").encode())
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    return

            def _replay(self, path: str, query: dict) -> None:
                if live.control is None:
                    self._json({"live": True})
                    return
                control = live.control
                if path == "/replay/info":
                    self._json(control.info())
                elif path == "/replay/seek":
                    step = int(query.get("step", ["0"])[0])
                    self._json(control.seek(step))
                elif path == "/replay/play":
                    self._json(control.play(query.get("on", ["0"])[0] == "1"))
                elif path == "/replay/step":
                    self._json(control.step(int(query.get("delta", ["1"])[0])))
                else:
                    self._json({"error": "unknown replay endpoint"}, 404)

        return Handler
