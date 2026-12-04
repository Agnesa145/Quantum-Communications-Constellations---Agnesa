# Algoritmet dhe formulat e përdorura

Ky dokument shpjegon (1) problemin dhe formulat e tij, (2) çfarë metrike optimizojmë, (3) secilin algoritëm me pseudokod dhe kompleksitet,
(4) pse zgjodhëm secilin, dhe (5) çfarë është e matur kundrejt çfarë është vetëm arsyetim.
Formulat e problemit janë marrë nga `src/udp.py` (UDP e ESA-s; e kontrolluar me kodin zyrtar të ngjitur nga ju, i njëjtë për TLE-të, kufijtë, konstantat dhe `combine_scores`); formulat e algoritmeve nga `src/solver.py`.

## 1. Problemi

Vektori i vendimit ka 20 variabla:

x = [a1, e1, i1, w1, η1] + [a2, e2, i2, w2, η2] + [S1, P1, F1] + [S2, P2, F2] + [r1, r2, r3, r4]

- Dy konstelacione Walker (orbita e rrethit ose pothuajse rrethore): a = gjysmëboshti, e = ekscentriciteti, i = pjerrësia,
  w = argumenti i perigjeut, η = cilësia e satelitit (1 deri 1000).
- S = numri i planeve, P = satelitë për plan, F = faktori i fazimit. Numri i satelitëve në konstelacion: N = S·P.
- r1..r4 = indekset e 4 rover-ave të zgjedhur nga 100 kandidatë (numra të plotë, 0 deri 99).
- 10 nga 20 variablat janë të plota (S, P, F për të dy konstelacionet dhe 4 rover-at). Pra problemi është i përzier (mixed-integer).

Konstanta: 7 motherships, 4 rover-a, 11 epoka kohore (epoka 0 nuk numërohet, pra 10 epoka në f1).

### Kostoja e një lidhjeje (skaji i grafit)
Nyjet: satelitët e dy konstelacioneve, motherships, rover-at. Një skaj ekziston kur ka vijë shikimi (LOS). Pesha e skajit nga i në j, ku d = distanca në km dhe η = cilësia e konstelacionit të nyjes j:

w(i,j) = −ln(η) + 2·ln(d)

Për lidhjet drejt rover-ave shtohet termi i këndit zenital: w += 1 / sin(π/2 − arccos(cos θz)). Nëse w del negative, vendoset 1000 (mbrojtje në UDP).

### Objektivat (të dy minimizohen)
- f1 = (1/34) · (1/10) · Σ_{epoka t=1..10} (1/(7·4)) Σ_{mothership m} Σ_{rover r} dist_t(m, r),
  ku dist_t është rruga më e shkurtër (Dijkstra) në grafin e epokës t. Nëse nuk ka rrugë, kontribuon 10 000.
- f2 = (η1·S1·P1 + η2·S2·P2) / 100 000.

### Kufizimet
- distanca minimale ndërmjet çdo dy rover-ave ≥ 3000 km;
- distanca minimale ndërmjet çdo dy nyjeve në çdo epokë ≥ 50 km.

## 2. Metrika e vlerësimit: hipervëllimi (2D)

Për një grup zgjidhjesh jo-të-dominuara {(f1_k, f2_k)}, të renditura rritës sipas f1, dhe pikë referente R = (1.2, 1.4):

HV = Σ_k (R1 − f1_k) · (f2_{k−1} − f2_k),  me f2_0 := R2.

Score = −HV · 10 000 (më negativ = më mirë). Lejohen maksimumi 100 zgjidhje. Llogaritja kërkon renditje: **O(n log n)**.
Kontributi i një pike në HV është një drejtkëndësh: (f1_{k+1} − f1_k)·(f2_{k−1} − f2_k), me f1_{n+1} := R1. Ky është baza e prerjes në SMS-EMOA.

## 3. Evaluatori i shpejtë (`fast_fitness`, `epoch_eval`)

UDP-ja origjinale ndërton graf me NetworkX dhe thërret Dijkstra për çdo çift (mothership, rover): rreth 0.5 s për vlerësim.
Version ynë:
1. Llogarit të gjitha distancat, këndet dhe LOS për të gjitha çiftet me një herë me `numpy` (`einsum`), pa cikle Python.
2. Ndërton matricën e peshave (në format të rrallë, `csr_matrix`) dhe thërret `scipy.sparse.csgraph.dijkstra` nga 5 burimet.
3. Ndalim i hershëm: nëse kufizimi i distancës midis rover-ave shkelet, kthen menjëherë (pa ndërtuar grafin).

Kompleksiteti për një vlerësim, me V = N1 + N2 + 7 + 4 ≤ 211 nyje: ndërtimi i matricës O(V²) për epokë, plus Dijkstra nga M burime me E = O(V²) skaje,
pra O(T · (V² + M·(E + V log V))) = **O(T·M·V²)** në rastin më të keq, me T = 10 epoka dhe M = 7. Kjo është rreth 3·10⁶ operacione elementare. Verifikimi: diferenca relative me UDP-në 6·10⁻¹⁶,
koha 0.013 deri 0.019 s kundrejt 0.48 deri 0.73 s (35 deri 60 herë më shpejt).

## 4. Algoritmet

Të gjitha punojnë mbi një front prej maksimumi 100 zgjidhjesh dhe vlerësojnë 64 fëmijë për gjeneratë (në paralel mbi 4 bërthama).
Kufizimet trajtohen duke hedhur poshtë fëmijët e papranueshëm (kufizim i vështirë): një zgjidhje hyn në front vetëm nëse f1 < 1.2, f2 < 1.4 dhe të dy kufizimet plotësohen.

### 4.1 Random
Zgjedh x të rastit brenda kufijve. Shërben vetëm si bazë krahasimi.

### 4.2 GA (mutacion)
Çdo fëmijë ngjan me një prind të zgjedhur rastësisht nga fronti.
Mutacioni i një variable të vazhdueshme: x_j ← x_j + N(0,1)·σ·(ub_j − lb_j) me σ = 10^U(SIG0, SIG1); për η përdoret shkallë logaritmike.
Variablat e plota: ose vlerë e re e rastit (pak gjasa), ose ± një hap i vogël. Pas mutacionit vlerat priten në kufij dhe të plotat rrumbullakohen.

### 4.3 DE (diferencë evolutive, rand/1/bin)
Për prindin p dhe tre individë të tjerë a, b, c nga fronti: v = a + F·(b − c), me F ∈ [0.3, 0.9];
çdo komponent merret nga v me probabilitet CR ∈ [0.2, 0.9], përndryshe nga p; të paktën një komponent merret gjithmonë nga v.

### 4.4 NSGA-II (përzgjedhje me distancë mbushjeje)
Pas bashkimit të prindërve me fëmijët, mbahen vetëm jo-të-dominuarit. Nëse ka më shumë se 100, hiqet pika me distancën më të vogël të mbushjes (crowding distance):
pika më e mbushur sipas objektivave (të normalizuara) hiqet e para. Kompleksiteti i prerjes: O(k log k) për rend.

### 4.4b SMS-EMOA (përzgjedhje me hipervëllim)
Si NSGA-II, por kur ka më shumë se 100 pika, hiqet ajo me **kontributin më të vogël në HV** (formula te seksioni 2), pasi rillogaritet pas çdo heqjeje.
Për m pika të tepërta kompleksiteti është O(m · k log k).
Ideja: popullata drejtohet nga e njëjta metrikë me të cilën vlerësohet rezultati.

### 4.5 Memetic (SMS-EMOA + rafinim lokal)
Faza 1 (eksplorim) është SMS-EMOA, ku fëmijët krijohen 70% me mutacion (4.2) dhe 30% me DE (4.3).
Faza 2 (rafinim, në pjesën e fundit të kohës) përsërit këto lëvizje lokale mbi frontin, duke pranuar vetëm ndryshime që rrisin HV, dhe mban versionin më të mirë (best-so-far):
- **sweep numrash**: për secilën pikë provon vlera fqinje për numrat e plotë (S, P, F, rover-at).
- **transplant**: kombinon pjesë të një zgjidhjeje me një tjetër (p.sh. konstelacioni i një zgjidhjeje me rover-at e një tjetre).
- **triple (S,P,F)**: ndryshon S, P, F bashkë dhe rishkallëzon η që f2 të mbetet afër.
- **orakull rover**: për çdo konstelacion të dhënë, llogarit koston e secilit rover kandidat dhe provon kombinimet më të mira të 4 rover-ave
  (kosto e llogaritur një herë për të gjithë 100 kandidatët në vend që të vlerësohet UDP-ja për çdo kombinim).
- **CMA-ES (versioni ynë)**: mbi 10 variablat reale, me numrat e plotë fiksë, duke maksimizuar përmirësimin e HV të frontit.

### 4.6 Faza me pesha (E, `--scalar`) — provuar mbi UDP-në e vërtetë, pa përmirësim
(Shih 4.7 për fazën me feta f2, që dha përmirësim.)
Për K = 40 pesha w ∈ (0,1): nis nga pika e frontit që minimizon g_w(f) = max(w·f̃1, (1−w)·f̃2) + 0.01·(f̃1 + f̃2) (f̃ = objektivat e normalizuar mbi frontin),
dhe e rafinon me CMA-ES vetëm për atë objektiv. Çdo pikë e lejueshme e vlerësuar hyn në front. Arsyetimi: një objektiv i vetëm është problem më i lehtë se ai me dy objektiva.

### 4.7 Faza me feta f2 (L, `--slice`) + rafinim — dha përmirësimin më të madh
Frontin e ndan në 24 nivele f2 (T). Për secilin nivel ekzekuton një DE global mbi të 20 variablat (numrat e plotë rrumbullakohen) që minimizon
g(x) = f1 + 20·max(0, f2 − T), me popullatë 48 të nisur nga pikat e frontit më afër T dhe mutacione të tyre; DE/rand-to-best me F ∈ [0.3, 0.9], CR ∈ [0.2, 0.9], 25% mutacion.
Çdo zgjidhje e lejueshme e gjetur hyn në front (jo-të-dominuarit, prerja me HV), dhe mbahet versioni më i mirë. Në fund kalon rafinimi i 4.5.
Rezultati i matur: nga GA −6426.56 në −6437.17 (feta +3.1, rafinim pas fetave +7.5), pastaj iterim i dytë në −6440.26 (+3.1). Nuk kemi ekzekutim kontrolli për të ndarë efektin e dy fazave; fitimet po zvogëlohen.

## 5. Kompleksiteti i përgjithshëm

Kostoja për gjeneratë ≈ 64 vlerësime · O(T·M·V²) + O(m²) për filtrimin e të dominuarve (m ≤ 164, i vektorizuar) + O(m·k log k) për prerjen.
**Vlerësimi i UDP-së është mbizotërues**, prandaj vendimi më i rëndësishëm i performancës ishte evaluatori i shpejtë (seksioni 3).
Rreth 230 vlerësime në sekondë me 4 bërthama; në 360 minuta eksplorim: rreth 77 000 gjenerata (rreth 5 milionë vlerësime).

Asnjë nga këto algoritme nuk garanton optimin global (problemi është jo i lëmuar dhe i përzier); janë heuristika.

## 6. Pse këto zgjedhje, dhe çfarë është e matur

| Pretendimi | Statusi |
|---|---|
| Evaluatori i shpejtë është i saktë dhe 35 deri 60 herë më i shpejtë | **I matur** (diferenca 6e-16) |
| Të gjitha algoritmet evolucionare janë shumë mbi random | **I matur** (rreth 470 pikë në 20 min) |
| SMS-EMOA përputhet me metrikën e vlerësimit | Arsyetim (teorik), jo i provuar |
| Me 600 min, GA dhe memetic arrijnë nivel të njëjtë | **I matur, një seed secili**: GA −6426.56, memetic −6425.08. Diferenca 1.5 pikë është brenda variancës (3.6 pikë mes dy ekzekutimeve 300-minutëshe me të njëjtat parametra); NSGA-II, SMS-EMOA dhe DE nuk janë ekzekutuar kaq gjatë |
| GA, DE, NSGA-II, SMS-EMOA dhe memetic krahasuar me të njëjtën kohë (20 min, 3 seed-e) | **I matur**: mesatare GA −6364.5, memetic −6354.1, SMS-EMOA −6351.2, NSGA-II −6349.6, DE −6338.6, random −5870.0; dallimet midis të parëve 4 janë brenda zhurmës (devijim 10 deri 28) |
| Rafinimi lokal ndihmon | I matur, por pak: +1.4 deri +5.6 pikë, ngec pas rreth 20 min |
| Faza me pesha (E) përmirëson rezultatin | **I provuar, nuk përmirëson**: 23 rrotullime nga zgjidhja GA (−6426.5603) pa asnjë ndryshim |
| Fetat f2 (L) + rafinim përmirësojnë rezultatin | **I matur**: −6426.56 në −6437.17 (+10.6), pastaj në −6440.26 (+3.1) në iterimin e dytë; nuk dihet cila fazë ka më shumë ndikim |
