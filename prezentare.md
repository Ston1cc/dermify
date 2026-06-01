# Prezentare — Dermify: Multi-Modal Skin Disease AI

**Durată estimată:** 10–15 minute  
**Persoana 1 (P1):** Date & Training CNN  
**Persoana 2 (P2):** Ensemble & Aplicație  

---

## P1 — Introducere (2 min)

> "Bună ziua. Proiectul nostru se numește **Dermify** și este un sistem AI pentru clasificarea leziunilor cutanate din imagini dermoscopice."

**De ce e importantă problema?**
- Melanomul are o rată de supraviețuire de **99%** dacă e detectat devreme — scade sub **30%** dacă metastazează
- Accesul la dermatolog e limitat în multe zone
- Un instrument de screening accesibil poate salva vieți

**Ce face aplicația?**
- Primește o imagine dermoscopică + date demografice ale pacientului
- Rulează **3 modele în paralel** și combină rezultatele
- Afișează probabilități per clasă + recomandare clinică

**Cele 5 clase recunoscute:**

| Clasă | Severitate |
|:---|:---:|
| Melanom | Periculos / Malign |
| Carcinom Bazocelular | Canceros |
| Keratoză Actinică | Pre-canceros |
| Keratoză Benignă | Benign |
| Nev Melanocitic (aluniță) | Benign |

---

## P1 — Date & Preprocesare (2 min)

**Dataset: HAM10000** (Human Against Machine with 10,000 images)
- 10,000+ imagini dermoscopice reale de pe Kaggle
- Include și metadata demografică: vârstă, sex, localizare anatomică

**Ce face `01_download_data.py`:**
- Descarcă automat via Kaggle API sau manual
- Balansează clasele — maxim **600 imagini per clasă** (evită skew-ul)
- Split reproducibil: **80% train / 10% val / 10% test**
- Salvează și CSV-urile cu metadata aliniate la fiecare split

**Augmentare date (training):**
- Flip orizontal & vertical, rotație ±20°
- ColorJitter (brightness, contrast, saturation)
- Normalizare ImageNet (mean/std)

---

## P1 — Modelul CNN (3 min)

**Arhitectură: Transfer Learning cu MobileNetV2**
- Backbone pre-antrenat pe ImageNet (1.2M imagini, 1000 clase)
- Înghețăm backbone-ul și adăugăm un **classifier head custom**

```
MobileNetV2 Backbone (înghețat)
        ↓
  1280-dim feature vector
        ↓
  Dropout(0.3)
  Linear(1280 → 128)
  ReLU
  Dropout(0.3)
  Linear(128 → 5)
        ↓
  Softmax → Probabilități per clasă
```

**Antrenare în 2 faze (`02_train_model.py`):**

| Fază | Ce se antrenează | Learning Rate | Epoci |
|:---|:---|:---:|:---:|
| Faza 1 | Doar classifier head | 1e-3 | 8 |
| Faza 2 | Toate layerele (fine-tune) | 1e-5 | 12 |

**Detalii tehnice:**
- Optimizer: Adam + ReduceLROnPlateau (patience=3, factor=0.5)
- Loss: CrossEntropyLoss
- Checkpoint automat la cel mai bun val accuracy
- Accelerare GPU automată cu CUDA (RTX 4050)

---

## P2 — Modelul Tabular + Ensemble (3 min)

> "Eu am lucrat pe a doua componentă — modelul care folosește datele demografice ale pacientului și sistemul de fuziune."

**De ce date demografice?**
- Vârsta, sexul și localizarea leziunii sunt factori clinici reali
- Un medic nu se uită doar la imagine — ia în considerare și profilul pacientului

**Ce face `02_train_tabular_ensemble.py`:**

1. **Preprocesare tabular** (`tabular_pipeline.py`):
   - Imputare vârstă lipsă cu mediana
   - OneHotEncoding pentru sex și localizare

2. **Random Forest Classifier:**
   - 150 arbori, `class_weight='balanced'`
   - Validare prin **Stratified 5-Fold Cross-Validation**

3. **Late-Fusion Ensemble:**
```
P_ensemble = 0.8 × P_imagine + 0.2 × P_tabular
```
   - Imaginea are greutate mai mare — e mai diagnostică
   - Datele demografice ajustează rezultatul

4. **Audit clinic:**
   - Rata False Negative pentru melanom (cazuri ratate)
   - Analiză fairness pe subgrupe demografice (sex, grupă de vârstă)

---

## P2 — Demo Live (3 min)

> "Acum vă arăt aplicația în acțiune."

**Pași demo:**
1. Deschide [aplicația Streamlit](https://share.streamlit.io) în browser
2. Uploadează o imagine dermoscopică din HAM10000
3. Setează: vârstă 65, sex Male, localizare Back
4. Arată cele 3 predicții side-by-side
5. Arată sidebar-ul cu Clinical Safety Stats (FNR melanom)
6. Demonstrează threshold slider pentru escaladare melanom

**Imagini recomandate pentru demo** (din `data/test/`):
- O imagine din folderul `melanoma/` — pentru a arăta escaladarea
- O imagine din `melanocytic_nevi/` — caz benign clar
- Evită fotografii normale de telefon — modelul e antrenat pe dermoscopie

---

## P2 — Concluzii (1 min)

**Ce am realizat:**
- Sistem multi-modal complet: CNN + Random Forest + Ensemble
- Aplicație web funcțională cu inferență în timp real
- Audit clinic: melanom FNR + fairness demografic
- Deployed public pe Streamlit Cloud

**Limitări cunoscute:**
- HAM10000 e biased spre tipuri de piele deschisă (Fitzpatrick I-III) — performanța pe piele închisă nu e validată
- Modelul nu știe să spună "nu știu" — orice imagine e clasificată în una din cele 5 clase
- Nu e un dispozitiv medical certificat

**Ce s-ar putea îmbunătăți:**
- Antrenare pe dataset mai divers (ISIC 2020)
- Detector out-of-distribution
- Comparație ResNet18 vs EfficientNet vs MobileNetV2

---

## Întrebări frecvente

**"De ce MobileNetV2 și nu un model mai mare?"**
> MobileNetV2 e optimizat pentru eficiență — funcționează bine și pe hardware limitat, perfect pentru un tool de screening accesibil.

**"Cum gestionați dezechilibrul claselor?"**
> Prin două mecanisme: balansarea la colectare (max 600/clasă) și `class_weight='balanced'` în Random Forest.

**"De ce 80/20 în ensemble și nu 50/50?"**
> Imaginea conține informație vizuală directă despre leziune. Datele demografice adaugă context, dar nu pot diagnostica singure.

**"Ce înseamnă False Negative Rate pentru melanom?"**
> Procentul de cazuri de melanom pe care modelul le ratează — le clasifică greșit ca benigne. E cea mai critică metrică clinică.
