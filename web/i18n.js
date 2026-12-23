/* EN/FR toggle: strings live in i18n/en.json + i18n/fr.json.
   atari/model.json says whether the Atari-trained network is published. Until then, keys ending in ".wait" replace the normal text. */
(function(){
  const d=document.documentElement, dict={};
  const load=l=>dict[l]?Promise.resolve(dict[l]):fetch('i18n/'+l+'.json').then(r=>r.json()).then(j=>dict[l]=j);
  let trained=false;
  window.atariModel=fetch('atari/model.json',{cache:'no-cache'}).then(r=>r.ok?r.json():{}).catch(()=>({})).then(m=>{trained=!!m.file;return m.file||null;});
  window.t=k=>{const D=dict[d.lang]||{},v=(!trained&&D[k+'.wait'])||D[k];return v==null?k:v;};
  window.setLang=function(l){return Promise.all([load(l),window.atariModel]).then(()=>{
    d.lang=l; try{localStorage.setItem('lang',l);}catch(e){}
    document.querySelectorAll('[data-i18n]').forEach(e=>e.textContent=t(e.dataset.i18n));
    document.querySelectorAll('[data-i18n-html]').forEach(e=>e.innerHTML=t(e.dataset.i18nHtml));
    document.querySelectorAll('[data-i18n-aria]').forEach(e=>e.setAttribute('aria-label',t(e.dataset.i18nAria)));
    document.querySelectorAll('[data-i18n-ph]').forEach(e=>e.setAttribute('placeholder',t(e.dataset.i18nPh)));
    document.title=t('meta.title');
    const m=document.querySelector('meta[name=description]'); if(m) m.content=t('meta.desc');
    document.querySelectorAll('.lang button').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.l===l)));
    window.dispatchEvent(new Event('langchange'));
  });};
  document.querySelectorAll('.lang button').forEach(b=>b.addEventListener('click',()=>setLang(b.dataset.l)));
  let saved=null; try{saved=localStorage.getItem('lang');}catch(e){}
  const q=new URLSearchParams(location.search).get('lang');
  window.i18nReady=setLang(q||saved||((navigator.language||'').toLowerCase().startsWith('fr')?'fr':'en'));
})();
