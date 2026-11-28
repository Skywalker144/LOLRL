// Original diagrams of trajectories, contact areas, and combat states.
const glyphs = {
  darius: {
    P: '<path d="M10 27l4-5 4 5-4 5zm10-8 4-5 4 5-4 5zm10 8 4-5 4 5-4 5z" fill="currentColor"/><path d="m14 37 10-5 10 5M24 9v3"/>',
    Q: '<circle cx="24" cy="24" r="6"/><path d="M15 11a16 16 0 1 1-6 18m2-8-2 8 8-1" stroke-width="4"/><path d="m29 9 3 4m8 3-4 3m3 13-4-2"/>',
    W: '<path d="m11 12 13 17m4-13 7 9m-14 4 15 7M26 9l9 8" stroke-width="3"/><path d="m23 36-4 5m9-2v4m5-6 4 3" opacity=".62"/>',
    E: '<path d="M14 11v11q0 10 10 10h11m-5-5 5 5-5 5" stroke-width="3.5"/><circle cx="14" cy="10" r="3" fill="currentColor"/><path d="M23 12h12m-5-5 5 5-5 5" opacity=".56"/>',
    R: '<path d="m24 7 6 16-6 5-6-5z" fill="currentColor"/><path d="M10 35h28m-23-7-5 4m23-4 5 4m-19 8h10" stroke-width="2.5"/><path d="M24 29v3" stroke="#fff0f0"/>',
  },
  renekton: {
    P: '<path d="M9 32a15 15 0 0 1 30 0M13 27l-3-2m8-8-2-3m8 1v-4m7 6 2-3m4 13 3-2"/><path d="m24 30 9-9m-18 15h18" stroke-width="3"/><circle cx="24" cy="30" r="3" fill="currentColor"/>',
    Q: '<path d="M13 13q24-1 24 17l-9-4q-1-8-15-13zm23 21q-22 8-26-11l9 3q2 7 17 8z" fill="currentColor"/><circle cx="24" cy="24" r="3" stroke="#fff2ca"/>',
    W: '<path d="m13 29 9-16m-1 23 10-17m-1 19 8-13" stroke-width="4"/><path d="m10 18 4 1m10 2 5 1m7 13 4 2" opacity=".55"/>',
    E: '<path d="M8 34h7l13-20h11m-6-5 6 5-6 5M12 27l7-11h7m-11 23h7l10-15" stroke-width="2.6"/><circle cx="8" cy="34" r="2" fill="currentColor"/>',
    R: '<path d="M10 19q13-15 27-4m1 4q7 11-5 17m-4 3q-19 3-20-15" stroke-width="3"/><path d="m25 13 8 12-5 9h-8l-5-9z" opacity=".5"/><path d="m23 19-2 6 6 3 2-6z" fill="currentColor"/>',
  },
  camille: {
    P: '<path d="m24 8 14 7v10q-1 8-14 15-13-7-14-15V15z"/><path d="M24 15v18M17 19l7-4 7 4v6l-7 8-7-8z" fill="currentColor" fill-opacity=".32"/>',
    Q: '<path d="m14 34 11-19 2 6-13 13zm9 2 11-22 3 8-14 14z" fill="currentColor"/><path d="m9 28 4-3m16 12 5-4M19 10l5 2"/>',
    W: '<path d="M12 32l22-21q6 7 6 19z" fill="currentColor" fill-opacity=".19"/><path d="M28 17q6 6 6 13m-12-7q3 4 3 8"/><circle cx="12" cy="32" r="2" fill="currentColor"/>',
    E: '<path d="M10 37 27 17m-3-5 5 1 2 6m-4-2 9 17m-5-1 5 1 2-5" stroke-width="2.7"/><path d="M34 9h7M39 13h4M37 17h6" opacity=".63"/><circle cx="10" cy="37" r="3" fill="currentColor"/>',
    R: '<path d="m24 8 14 8v16l-14 8-14-8V16z" fill="currentColor" fill-opacity=".15"/><path d="m24 15 8 4v10l-8 4-8-4V19z" opacity=".65"/><circle cx="24" cy="24" r="4" fill="currentColor"/>',
  },
  ahri: {
    P: '<path d="M9 23a15 15 0 1 1 6 13M8 29l3 6 7-1"/><path d="M24 17v14m-7-7h14" stroke-width="4"/><path d="M24 8v4m12 11h5" opacity=".55"/>',
    Q: '<path d="M9 23q12-17 28-5m-8 0 8 0-3-7M39 26q-12 14-29 7m8-3-8 3 7 4"/><circle cx="26" cy="23" r="5" fill="currentColor" stroke="#f1fffb"/>',
    W: '<path d="M13 35a13 13 0 0 1 7-21m7-1a13 13 0 0 1 8 20m-4 4q-6 4-11 1" opacity=".58"/><circle cx="24" cy="12" r="4" fill="currentColor"/><circle cx="36" cy="34" r="4" fill="currentColor"/><circle cx="12" cy="34" r="4" fill="currentColor"/>',
    E: '<path d="M10 31q4-14 15-10m-7-4 7 4-7 5m19 6q-5-8-12-6" stroke-width="2.8"/><circle cx="34" cy="15" r="5" fill="currentColor"/><path d="m29 12-3-3m13 9 3 2" opacity=".63"/>',
    R: '<path d="m10 35 9-11 7 4 12-16m-7 1 7-1 1 7" stroke-width="3"/><path d="m9 26 5-7m8 20 4-5m4-15 3-4" opacity=".5"/><circle cx="19" cy="24" r="2.5" fill="currentColor"/><circle cx="26" cy="28" r="2.5" fill="currentColor"/>',
  },
  jayce: {
    P: '<path d="M10 24h8m12 0h8M19 13v22m10-22v22" stroke-width="3"/><path d="m24 11-2 7 4-2-2 7m0 2-2 7 4-2-2 7" stroke="#fff3bd"/>',
    Q: '<path d="M9 24h21m-19-6h13m-13 12h13" opacity=".66"/><circle cx="32" cy="24" r="8" fill="currentColor" fill-opacity=".34"/><path d="m32 18 4 6-4 6-4-6z" fill="currentColor"/>',
    W: '<path d="M10 14h19m-19 10h25m-25 10h19" stroke-width="3"/><path d="m29 11 5 3-5 3m6 4 5 3-5 3m-6 4 5 3-5 3" fill="currentColor"/>',
    E: '<path d="m11 17 10-6v26l-10-6zm16 0 10-6v26l-10-6z" fill="currentColor" fill-opacity=".13"/><path d="M12 24h26m-4-4 4 4-4 4" stroke="#fff3bd"/>',
    R: '<path d="M12 10h22l5 4-5 4H12z"/><path d="M24 20v10m-4-4 4 4 4-4" stroke-width="3"/><path d="M17 32h14v9H17z" fill="currentColor" opacity=".65"/>',
  },
  hammer: {
    Q: '<path d="M24 8v19m-6-5 6 5 6-5" stroke-width="3.5"/><path d="m10 34 14-5 14 5-14 5z" fill="currentColor" fill-opacity=".38"/><path d="m11 25 4 3m22-3-4 3m-14 13h10"/>',
    W: '<circle cx="24" cy="24" r="14" fill="currentColor" fill-opacity=".17"/><path d="m23 13-7 13h8l-1 9 9-14h-9z" fill="currentColor"/><path d="m8 16 3 2m28-2-3 2m3 14-3-2m-25 0-3 2"/>',
    E: '<path d="M12 12v24m2-12h21m-7-7 7 7-7 7" stroke-width="3"/><path d="M14 20l-4 4 4 4M22 15l4 2m-4 16 4-2" opacity=".59"/><circle cx="37" cy="24" r="4" fill="currentColor"/>',
    R: '<path d="M17 8h14v9H17z"/><path d="M24 19v10m-4-4 4 4 4-4" stroke-width="3"/><path d="M12 32h22l5 4-5 4H12z" fill="currentColor" opacity=".65"/>',
  },
};

const palette = {
  darius:["#351126","#ffa3aa"], renekton:["#34201c","#ffd47e"],
  camille:["#162544","#9ef1f0"], ahri:["#192b47","#9af5ca"],
  jayce:["#222751","#acd9ff"], hammer:["#352441","#f6ce9a"],
};

function svgIcon([background,ink],markup) {
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 48">
    <defs><radialGradient id="back"><stop stop-color="${background}"/>
    <stop offset="1" stop-color="#101321"/></radialGradient></defs>
    <rect width="48" height="48" rx="5" fill="url(#back)"/>
    <rect x="2" y="2" width="44" height="44" rx="4" fill="none" stroke="${ink}" stroke-opacity=".27"/>
    <g fill="none" color="${ink}" stroke="currentColor" stroke-width="2" stroke-linejoin="round" stroke-linecap="round">${markup}</g>
  </svg>`;
  return `data:image/svg+xml,${encodeURIComponent(svg)}`;
}

const icons = new Map(Object.entries(glyphs).map(([id,skills])=>[id,
  Object.fromEntries(Object.entries(skills).map(([key,markup])=>[key,svgIcon(palette[id],markup)])),
]));

const flash = svgIcon(["#332c23","#ffe599"],
  '<path d="m26 7-14 20h12l-3 14 16-22H25z" fill="currentColor"/><path d="M9 12h7m-7 5h4m24 16h3m-6 5h6" opacity=".57"/>');

export function abilityIcon(id,key,form=0) {
  const skills = id!=="hammer" ? icons.get(id) : undefined;
  if (!skills) return undefined;
  if (key==="F") return flash;
  if (id==="jayce" && form===1 && Object.hasOwn(icons.get("hammer"),key)) return icons.get("hammer")[key];
  return Object.hasOwn(skills,key) ? skills[key] : undefined;
}
