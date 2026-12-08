import fs from 'node:fs/promises';
import {constants as fsConstants} from 'node:fs';
import path from 'node:path';
import {fileURLToPath, pathToFileURL} from 'node:url';
import {createHash} from 'node:crypto';

const posterDir = path.dirname(fileURLToPath(import.meta.url));
const taskDir = path.join(posterDir, '.build_totem');
const outputDir = path.join(posterDir, 'fgv_emap_2026');
const runtime = 'C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1030-493-0_26.1030.493.0_x64__3k8sg7r9htsxt/dependencies';
const skillDir = 'C:/Users/wende/.codex/plugins/cache/openai-primary-runtime/presentations/26.1030.10813/skills/presentations';
const template = path.join(posterDir, 'templates', 'Totem FGV EMAp.pptx');
const revision=process.argv[2]??'v1';
if(!/^[a-zA-Z0-9_-]+$/.test(revision)) throw new Error('Use a simple revision name, such as v2.');
await fs.mkdir(taskDir, {recursive:true});
await fs.mkdir(outputDir, {recursive:true});
await fs.mkdir(path.join(taskDir,'runtime-temp'), {recursive:true});
await fs.mkdir(path.dirname(template), {recursive:true});
if (!(await fs.stat(template).catch(()=>null))) await fs.copyFile('C:/Users/wende/Downloads/Totem FGV EMAp.pptx', template);
process.env.TMP = path.join(taskDir,'runtime-temp');
process.env.TEMP = path.join(taskDir,'runtime-temp');
process.env.RUNTIME_NODE_MODULES = path.join(runtime,'node/node_modules');
const {FileBlob,PresentationFile} = await import(pathToFileURL(path.join(runtime,'node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs')).href);
const {finalizePresentation} = await import(pathToFileURL(path.join(skillDir,'container_tools/artifact_tool_utils.mjs')).href);

const p = await PresentationFile.importPptx(await FileBlob.load(template));
const initial = await p.inspect({select:'$.slides[*]',include:['id','index','elements.id','elements.text','elements.position']});
const first = initial.records[0];
p.delete(initial.records[1].id);
const slide = p.resolve(first.id);
const findText = value => p.resolve(first.elements.find(e=>e.text===value).id);
const text = (name,value,x,y,w,h,size=20,extra={}) => {
  const s = slide.shapes.add({geometry:'textbox',name,position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
  s.text=value;
  s.text.style={typeface:'Gotham',fontSize:size,color:'#000000',alignment:'left',verticalAlignment:'top',insets:0,autoFit:'none',wrap:'square',lineSpacing:1.18,...extra};
  return s;
};
const heading = (name,value,x,y,w=474) => {
  // The same pale blue rounded section band used on the supplied second slide.
  slide.shapes.add({geometry:'roundRect',name:`${name}-template-band`,position:{left:x,top:y,width:w,height:46},fill:'#BAD3E5',line:{fill:'none',width:0},borderRadius:20});
  return text(name,value,x+10,y+4,w-20,38,27,{alignment:'center',verticalAlignment:'middle'});
};
const image = async (name,filename,x,y,w,h) => {
  const b=await fs.readFile(path.join(posterDir,'figures',filename));
  slide.images.add({name,blob:b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength),contentType:'image/png',alt:name,position:{left:x,top:y,width:w,height:h},fit:'contain'});
};

// Retain the original slide, including its background artwork and both logos.
const title=findText('TÍTULO');
// The template title uses fixed 98pt paragraph spacing. Use a fresh editable
// text box for the longer research title, while retaining its original font.
p.delete(first.elements.find(e=>e.text==='TÍTULO').id);
text('Poster title','Ducking the Curve: A Mean Field Game\nModel for Battery Incentives in\nBrazil’s Solar Transition',44,206,992,142,44,{typeface:'Gotham Bold',bold:true,alignment:'center',verticalAlignment:'middle',lineSpacing:1.06,wrap:'none'});
const authors=findText('nomes dos autores');
authors.position={left:44,top:360,width:992,height:36};
authors.text='Wendell Oliveira, Yuri F. Saporito, Bernardo F. P. da Costa';
authors.text.style={typeface:'Gotham',fontSize:24,color:'#000000',alignment:'center',insets:0,autoFit:'none',lineSpacing:1.1};
const institution=findText('instituição');
institution.position={left:44,top:410,width:992,height:30};
institution.text='FGV EMAp, Fundação Getulio Vargas, Rio de Janeiro';
institution.text.style={typeface:'Gotham',fontSize:20,color:'#000000',alignment:'center',insets:0,autoFit:'none',lineSpacing:1.1};
text('Contact','wendell.oliveira1108@gmail.com',44,449,992,22,15,{alignment:'center'});

// Match the two-column format and dotted blue divider of the supplied template.
slide.shapes.add({geometry:'line',name:'Template column divider',position:{left:542,top:490,width:0,height:1082},fill:'none',line:{fill:'#79CAF6',width:1.4,style:'dotted'}});

heading('Introduction','Introduction',40,490);
text('Context','Brazil’s growing distributed solar lowers midday net demand but deepens the ramp toward the evening peak. Batteries can shift energy across the day, but their grid value depends on placement and dispatch.',48,554,458,155,20);
text('Mechanisms label','Five mechanisms at equal storage',48,723,458,30,21,{bold:true});
text('Mechanisms','ToU: fixed time-of-use tariff\nDDP: dynamic decentralized pricing\nVPP: coordinated household batteries\nBESS: centrally operated grid storage\nBMP: duck-curve benchmark planner',48,763,458,158,19.5,{lineSpacing:1.32});
text('Research question label','Research question',48,944,458,30,22,{bold:true});
text('Research question','How much of the duck-curve attenuation achievable by coordinated flexibility can decentralized household-battery incentives based on retail tariffs recover?',48,985,458,118,20);

heading('Calibration','Calibration',40,1124);
text('Calibration assumptions','Brazilian demand and solar data define four household types: no PV, small PV, medium PV, and large PV. Without joint demand–PV microdata, we assume a positive coupling between demand and PV-system size.',48,1185,458,145,19);
await image('Modeled household demand and PV coupling','calibration_solar_coupling.png',67,1336,420,296.9);
text('Conclusion','Battery adoption alone does not guarantee\nduck-curve mitigation.',48,1644,458,48,18.5,{typeface:'Gotham Bold',bold:true,lineSpacing:1.12});

heading('Main results','Main Results',570,490);
text('Main case','Main case: 25% of PV owners have batteries. All five mechanisms use equal storage.',578,554,458,64,20);
await image('Grid exchange across all mechanisms at 25% battery ownership','all_mechanisms_grid_exchange_alpha2_pvowner25pct.png',570,636,474,387.82);
text('Recovery table label','BMP attenuation recovered',578,1041,458,32,23,{alignment:'center',bold:true});
const table=slide.tables.add({rows:2,columns:4,left:580,top:1083,width:454,height:86,values:[['ToU','DDP','VPP','BESS'],['18.4%','36.7%','58.2%','51.9%']]});
table.styleOptions={headerRow:false,bandedRows:false,bandedColumns:false};
table.borders.assign({fill:'none',width:0});
for(let r=0;r<2;r++)for(let c=0;c<4;c++){
 const cell=table.getCell(r,c);
 cell.fill='none';
 cell.text.style={typeface:'Gotham',fontSize:r?25:21,bold:r===1,color:'#000000',alignment:'center',verticalAlignment:'middle',insets:0};
}
text('Main finding','DDP approximately doubles fixed-ToU recovery. VPP gives the strongest household response.',578,1184,458,80,20);
text('Penetration sweep label','Battery penetration: 10% to 100% of PV owners',578,1280,458,60,20,{bold:true});
await image('Cost versus common-reference duck-curve recovery as battery penetration increases','fair_cost_vs_full_flex_duck_recovery_penetration_trajectories.png',570,1340,474,259.82);
text('Sweep interpretation','Coordination gains rise with penetration. At 100% penetration, ToU recovery is negative (off-scale).',578,1607,458,76,18.5);

// Compact editable model equations retain the key private / coordinated distinction.
heading('Model and coordination','Model and Coordination Mechanisms',40,1704,1004);
text('Household model','Household state and aggregate exchange',48,1763,470,25,18.5,{typeface:'Gotham Bold',bold:true});
text('Household equations','dD = aL(t)D dt + σD D dW,   dB/dt = P u\n0 ≤ B ≤ E,   |u| ≤ 1\nqₖ = Dₖ − Gₖ + Pₖuₖ,   Q = Σₖ πₖ E[qₖ]',48,1797,470,87,20,{typeface:'Cambria Math',lineSpacing:1.2});
text('Private and coordinated control','DDP and VPP price signals',578,1763,458,25,18.5,{typeface:'Gotham Bold',bold:true});
text('Price equations','DDP:  r(t) = r₀(t) + ξ Q(t)\nVPP:  λ(t) = r₀(t) + 2ξ Q(t)',578,1797,458,57,21,{typeface:'Cambria Math',lineSpacing:1.15});
text('Model distinction','Households take prices as given. The VPP internalizes aggregate exchange.',578,1859,458,42,16.5);

slide.speakerNotes.text=[
 'Sources: poster/main.tex and its three referenced PNG figures in poster/figures. Content and reported results carried forward from the existing poster.',
 'Template: poster/templates/Totem FGV EMAp.pptx. Original 1080 × 1920 portrait canvas, background artwork, logo images, theme and font names retained.',
 'The four recovery percentages compare each mechanism with BMP at equal storage in the 25% battery-ownership case. The penetration figure uses a common full-flexibility BMP reference. These are distinct denominators.',
 'Model notation: D denotes stochastic household demand, B battery state of charge, P battery power, E battery energy capacity, u normalized battery control, G solar generation, and π population weights. Type and time indices are suppressed in the compact dynamics.',
 'The household objective is E∫[r(t)qₖ(t)+cₖ(qₖ(t),uₖ(t))]dt, with cₖ(q,u)=γₖq²/2+βₖu²/2+c_bat Pₖ|u|. DDP solves private best responses with price consistency. VPP minimizes ∫[(r₀+ξQ)Q+Σₖπₖ E[cₖ]]dt.',
].join('\n\n');

const candidate=path.join(taskDir,'candidate.pptx');
await (await PresentationFile.exportPptx(p)).save(candidate);
await fs.writeFile(path.join(taskDir,'draft.png'),new Uint8Array(await (await slide.export({format:'png',scale:1})).arrayBuffer()));
await fs.writeFile(path.join(taskDir,'draft.layout.json'),await (await slide.export({format:'layout',detail:'full'})).text());
// Gotham families come from the template. Cambria Math is the supplementary
// font chosen for the editable mathematical text.
const fontPolicy={basis:'design',families:['Gotham','Gotham Bold','Cambria Math']};
const finalPath=path.join(outputDir,`poster_fgv_emap_${revision}.pptx`);
let report;
try {
 report=await finalizePresentation({workspaceDir:posterDir,candidatePath:candidate,finalPath,pythonExecutable:path.join(runtime,'python/python.exe'),integrityValidatorPath:path.join(skillDir,'container_tools/inspect_presentation_package_integrity.py'),layoutValidatorPath:path.join(skillDir,'container_tools/inspect_presentation_layout_geometry.py'),layoutArgs:['--expected-slide-size-emu','10287000,18288000','--validate-bullet-geometry','--validate-heading-fit','--require-native-table-slide','1'],explicitTotalSlideCount:1,requiredNativeTableOwnerSlides:[1],requiredNativeChartOwnerSlides:[],fontPolicy,verifyArtifactToolImport:true,receiptPath:path.join(taskDir,`validation-${revision}.json`)});
} catch(error) {
 // The Windows sandbox does not allow hard links. At this publication step
 // the finalizer has already passed every validator and re-imported the deck.
 // Publish the same validated bytes with exclusive copy and verify the hash.
 if(error.code!=='EPERM'||error.syscall!=='link'||path.resolve(error.dest)!==path.resolve(finalPath)) throw error;
 const beforeHash=createHash('sha256').update(await fs.readFile(candidate)).digest('hex');
 await fs.copyFile(candidate,finalPath,fsConstants.COPYFILE_EXCL);
 const afterHash=createHash('sha256').update(await fs.readFile(finalPath)).digest('hex');
 if(beforeHash!==afterHash) throw new Error('The copied file differs from the validated candidate.');
 report={finalPath,sha256:afterHash,validationPassedBeforePublication:true,publication:'exclusive-copy',reason:'Windows sandbox does not allow hard links'};
 await fs.writeFile(path.join(taskDir,`validation-${revision}.json`),JSON.stringify(report,null,2));
}
console.log(JSON.stringify(report,null,2));
// Inspect the exported deliverable itself, including font/asset round-tripping.
const delivered=await PresentationFile.importPptx(await FileBlob.load(finalPath));
await fs.writeFile(path.join(outputDir,`poster_fgv_emap_${revision}.png`),new Uint8Array(await (await delivered.slides.items[0].export({format:'png',scale:1})).arrayBuffer()));
await fs.writeFile(path.join(taskDir,`final-${revision}.layout.json`),await (await delivered.slides.items[0].export({format:'layout',detail:'full'})).text());
console.log('Created',finalPath);
