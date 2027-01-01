// ==UserScript==
// @name         Supreme Finder
// @description  Finds your piece, adds one to your cart and fills your address. You check out and pay.
// @version      1.1
// @updateURL    https://raw.githubusercontent.com/ryofencellc-collab/cb-perps-bot/supreme-finder/supreme-finder.user.js
// @downloadURL  https://raw.githubusercontent.com/ryofencellc-collab/cb-perps-bot/supreme-finder/supreme-finder.user.js
// @match        https://us.supreme.com/*
// @grant        none
// @inject-into  auto
// @run-at       document-end
// @noframes
// ==/UserScript==
(function(){
if(window.top!==window||document.getElementById('pfbtn'))return;
function openFinder(){
var d=document,L=localStorage,I='pfnd',o=d.getElementById(I);if(o)o.remove();
var P=JSON.parse(L.pfnd||'{}'),day=new Date().toDateString();
function n(t){return(t||'').toLowerCase().normalize('NFD').replace(/[^a-z0-9]+/g,' ').trim()}
function has(t,k){t=' '+n(t)+' ';return n(k).split(' ').every(function(w){return t.indexOf(' '+w)>-1})}
function z(t){t=n(t).replace(/ /g,'');return({small:'s',medium:'m',large:'l',xlarge:'xl',xxlarge:'xxl','2xl':'xxl'})[t]||t}
function E(t,c,p,x){var e=d.createElement(t);e.style.cssText=c;if(x)e.textContent=x;if(p)p.appendChild(e);return e}
var b=E('div','position:fixed;left:8px;right:8px;bottom:84px;z-index:2147483647;max-height:70vh;overflow:auto;background:#fff;color:#111;border:2px solid #111;border-radius:12px;padding:12px;font:16px/1.4 sans-serif',d.body);b.id=I;
var C=/\/checkouts?(\/|$)/.test(location.pathname),K=C?'pfme':'pfnd',V=C?JSON.parse(L.pfme||'{}'):P,
F=C?[['email','Email'],['firstName','First name'],['lastName','Last name'],['address1','Address'],['address2','Apt, unit'],['city','City'],['zone','State, like NY'],['postalCode','ZIP code'],['phone','Phone']]:[['k','Piece'],['c','Color'],['s','Size'],['t','Backup size']],
box=E('div','',b);
F.forEach(function(f){var l=E('label','display:inline-block;width:48%;margin:0 1% 6px 0;font-size:13px',box,f[1]),i=E('input','display:block;width:100%;box-sizing:border-box;font-size:16px;padding:8px;border:1px solid #888;border-radius:6px;background:#fff;color:#111',l);i.dataset.k=f[0];i.autocomplete='off';i.value=V[f[0]]||'';i.oninput=function(){V[f[0]]=i.value;L[K]=JSON.stringify(V)}});
var q=[E('button','width:78%;padding:13px;font-size:17px;background:#111;color:#fff;border:0;border-radius:8px',b,C?'Fill the form':'Go'),E('button','width:20%;margin-left:2%;padding:13px 0;font-size:17px;background:#eee;color:#111;border:0;border-radius:8px',b,'Close')],m=E('div','margin-top:8px',b);m.setAttribute('role','status');
function put(e,v){var p=e.tagName==='SELECT'?HTMLSelectElement:HTMLInputElement;e.dispatchEvent(new Event('focus'));Object.getOwnPropertyDescriptor(p.prototype,'value').set.call(e,v);['input','change'].forEach(function(t){e.dispatchEvent(new Event(t,{bubbles:true}))});e.dispatchEvent(new FocusEvent('focusout',{bubbles:true}))}
function fill(){
var A={email:'email',firstName:'given-name',lastName:'family-name',address1:'address-line1',address2:'address-line2',city:'address-level2',zone:'address-level1',postalCode:'postal-code',phone:'tel'},miss=[];
F.forEach(function(f){var k=f[0],v=(V[k]||'').trim();if(!v)return;
var e=[].filter.call(d.querySelectorAll('input[name="'+k+'"],select[name="'+k+'"],input[autocomplete~="'+A[k]+'"],select[autocomplete~="'+A[k]+'"]'),function(x){return!b.contains(x)&&!x.disabled&&x.type!=='hidden'&&x.offsetParent&&!/billing/.test(x.autocomplete)})[0];
if(!e)return miss.push(f[1]);
if(e.tagName==='SELECT'){var o=[].filter.call(e.options,function(x){return n(x.value)===n(v)||n(x.textContent)===n(v)})[0];if(!o)return miss.push(f[1]);v=o.value}
if(e.value!==v)put(e,v)});
box.style.display='none';q[0].textContent='Edit my details';q[0].onclick=function(){box.style.display='';q[0].textContent='Fill the form';q[0].onclick=fill;say('')};
say(miss.length?'Fill these in yourself: '+miss.join(', ')+'.':'Filled. Check it, add your card, then pay.')}
function say(t){m.textContent=t}
function find(){
var a=[].filter.call(d.querySelectorAll('a[href*="/products/"]'),function(x){
var im=x.querySelector('img'),p=x.closest('li,article')||x;
x.T=[x.textContent,x.title,x.getAttribute('aria-label'),im&&im.alt,x.getAttribute('href'),p.querySelectorAll('a[href*="/products/"]').length<3?p.textContent:''].join(' ');
return has(x.T,P.k)});
if(!a.length)return say('No match on this page. Check your words, or refresh it yourself.');
var g=P.c?a.filter(function(x){return has(x.T,P.c)}):a,y=g.filter(function(x){return!/sold ?out/i.test(x.T)})[0];
if(!y){a[0].style.outline='4px solid #e00';a[0].scrollIntoView({block:'center'});return say(g.length?'Found it, but it says sold out.':'Found the piece, not that color. Tap the one you want.')}
say('Found it. Opening...');try{sessionStorage.pfgo='1'}catch(e){}y.click()}
function add(){
if(!has(d.title+' '+[].map.call(d.querySelectorAll('h1,h2'),function(h){return h.textContent}).join(' ')+' '+location.pathname,P.k))return say('This page is not your piece. Go back to the shop page.');
if(P.d===day)return say('You already added one piece today.');
var f=d.querySelector('form[action*="/cart/add"]')||d,w=[P.s,P.t].filter(Boolean),ok=!w.length,got='';
w.some(function(s){
var e=[].filter.call(f.querySelectorAll('option'),function(x){return!x.disabled&&!/sold ?out/i.test(x.textContent)&&x.textContent.split(/[\/|,-]| - /).concat(x.textContent).some(function(t){return z(t)===z(s)})})[0];
if(e){var l=e.closest('select');l.value=e.value;['input','change'].forEach(function(v){l.dispatchEvent(new Event(v,{bubbles:true}))});got=s;return ok=true}
e=[].filter.call(f.querySelectorAll('label,button,[role=radio]'),function(x){return!b.contains(x)&&z(x.textContent)===z(s)&&!x.disabled&&x.getAttribute('aria-disabled')!=='true'&&!(x.control&&x.control.disabled)})[0];
if(e){e.click();got=s;return ok=true}});
if(!ok)return say('Your size is not available here.');
setTimeout(function(){
var c=[].filter.call(d.querySelectorAll('button,input[type=submit]'),function(x){return!b.contains(x)&&/add to (cart|bag|basket)/i.test(x.textContent+' '+(x.value||'')+' '+(x.getAttribute('aria-label')||''))})[0];
if(!c||c.disabled)return say('Could not add it. It may be sold out. Try the page yourself.');
c.click();P.d=day;L.pfnd=JSON.stringify(P);say('Tapped Add to cart'+(got?', size '+got:'')+'. Check the cart, then pay.')},200)}
q[1].onclick=function(){b.remove()};
if(C){q[0].onclick=function(){if(!V.email||!V.address1)return say('Add your email and address first.');fill()};if(V.email&&V.address1)fill();else say('Type your details once. They stay on this phone.');return}
q[0].onclick=function(){if(!n(P.k))return say('Type your piece first.');/\/products\//.test(location.pathname)?add():find()};
if(P.d===day)say('You already added one piece today.');
}
function start(){
var t=document.createElement('button');t.id='pfbtn';t.type='button';t.textContent='Finder';
t.style.cssText='position:fixed;right:12px;bottom:92px;z-index:2147483646;background:#da3832;color:#fff;border:0;border-radius:24px;padding:13px 18px;font:bold 16px sans-serif';
t.onclick=openFinder;document.body.appendChild(t);
var go=false;try{go=sessionStorage.pfgo==='1';sessionStorage.removeItem('pfgo')}catch(e){}
if(go&&/\/products\//.test(location.pathname))openFinder()}
document.body?start():addEventListener('DOMContentLoaded',start)
})();
