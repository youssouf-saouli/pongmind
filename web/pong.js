// Browser recreation of Atari/arcade Pong (the ROM itself cannot be shipped).
// Rules mimic the ALE "Pong" game: first to 21, the bounce angle depends on WHERE the
// ball hits the paddle (8 segments, like the 1972 arcade circuit), the ball gets faster
// after 4 and 12 hits, serves go toward the player who just lost the point.
// AI = the MLP (6 -> 128 -> 128 -> 3) trained in pong_custom_env.py, same normalized inputs.
const W=640,H=480,PW=12,PH=56,BALL=12,PS=8,WALL=16,WIN=21,VMAX=21,OPP=0.62;
const SPEEDS=[6,8,10];            // px/frame stages (ALE-like speed-up)
const ANG=[-3,-2,-1,-0.5,0.5,1,2,3]; // vy per segment, in units of 1.6 px/frame
const clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
let net=null,sfx=()=>{};
function dense(x,w,b,relu){return w.map((row,i)=>{let s=b[i];for(let j=0;j<row.length;j++)s+=row[j]*x[j];return relu?Math.max(0,s):s;});}
function qvalues(s){const h1=dense(s,net["fc1.weight"],net["fc1.bias"],1);const h2=dense(h1,net["fc2.weight"],net["fc2.bias"],1);return dense(h2,net["fc3.weight"],net["fc3.bias"],0);}
const g={};
function serve(dir){g.bx=W/2;g.by=WALL+40+Math.random()*(H-2*WALL-80);g.hits=0;g.stage=0;g.wait=45;
  g.vx=dir*SPEEDS[0];g.vy=(Math.random()<.5?-1:1)*1.6*(1+Math.floor(Math.random()*2));}
function reset(){g.ay=H/2;g.oy=H/2;g.as=0;g.os=0;g.over=false;serve(Math.random()<.5?-1:1);}
function state(){return[g.bx/W,g.by/H,g.vx/VMAX,g.vy/VMAX,g.ay/H,g.oy/H];}
function bounce(py,dir){
  const seg=clamp(Math.floor((g.by-(py-PH/2-BALL/2))/((PH+BALL)/8)),0,7);
  g.hits++;g.stage=g.hits>=12?2:g.hits>=4?1:0;
  g.vx=dir*SPEEDS[g.stage];g.vy=ANG[seg]*1.6*(1+g.stage*.25);sfx("paddle");}
function step(action,oppAction){
  const half=PH/2;
  if(action===1)g.ay-=PS;else if(action===2)g.ay+=PS;
  if(oppAction==null){g.oy+=clamp(g.by-g.oy,-PS*OPP,PS*OPP);}else if(oppAction===1)g.oy-=PS;else if(oppAction===2)g.oy+=PS;
  g.ay=clamp(g.ay,WALL+half,H-WALL-half);g.oy=clamp(g.oy,WALL+half,H-WALL-half);
  if(g.over)return; if(g.wait>0){g.wait--;return;}
  g.bx+=g.vx;g.by+=g.vy;
  if(g.by<WALL+BALL/2||g.by>H-WALL-BALL/2){g.vy=-g.vy;g.by=clamp(g.by,WALL+BALL/2,H-WALL-BALL/2);sfx("wall");}
  const ax=W-40-PW, ox=40;
  if(g.vx>0&&g.bx+BALL/2>=ax&&g.bx+BALL/2<=ax+PW+Math.abs(g.vx)&&Math.abs(g.by-g.ay)<=half+BALL/2){bounce(g.ay,-1);g.bx=ax-BALL/2;}
  if(g.vx<0&&g.bx-BALL/2<=ox+PW&&g.bx-BALL/2>=ox-Math.abs(g.vx)&&Math.abs(g.by-g.oy)<=half+BALL/2){bounce(g.oy,1);g.bx=ox+PW+BALL/2;}
  if(g.bx>W+BALL){g.os++;sfx("score");serve(1);}else if(g.bx<-BALL){g.as++;sfx("score");serve(-1);}
  if(g.as>=WIN||g.os>=WIN)g.over=true;
}
// Backup game: index.html uses it only when the real Atari emulator (atari.js) or its model cannot load.
// Contract used by index.html: reset(), step(aiAction, oppAction|null), state(), g (draw data).
// Both games register in window.PongBackends: "recreation" here, "atari" in atari.js.
window.PongBackends=window.PongBackends||{};
window.PongDemo={W,H,PW,PH,BALL,WALL,WIN,g,reset,step,state,qvalues,setNet:n=>net=n,setSfx:f=>sfx=f};
window.PongBackends.recreation=window.PongDemo;
