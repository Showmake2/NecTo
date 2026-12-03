'use strict';
// Publication display mode only; the inference APIs and model remain unchanged.
if(new URLSearchParams(window.location.search).get('layout')==='figure5'){
  const link=document.createElement('link');link.rel='stylesheet';link.href='/static/figure5-compact.css';document.head.append(link);
}
