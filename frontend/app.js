// Image analysis page

let selectedFile = null;
let analysisResult = null;

// DOM Elements
const uploadArea = document.getElementById('uploadArea');
const fileInput = document.getElementById('fileInput');
const imagePreview = document.getElementById('imagePreview');
const previewImg = document.getElementById('previewImg');
const removeImageBtn = document.getElementById('removeImage');
const notesInput = document.getElementById('notes');
const analyzeBtn = document.getElementById('analyzeBtn');
const loadingIndicator = document.getElementById('loadingIndicator');
const resultsSection = document.getElementById('resultsSection');
const pdfReportBtn = document.getElementById('pdfReportBtn');
const docxReportBtn = document.getElementById('docxReportBtn');
const errorMessage = document.getElementById('errorMessage');
const analyzeAnotherBtn = document.getElementById('analyzeAnotherBtn');

// Event Listeners
uploadArea.addEventListener('click', () => fileInput.click());
fileInput.addEventListener('change', handleFileSelect);
removeImageBtn.addEventListener('click', event => {
    event.stopPropagation();  // The surrounding area opens the file dialog
    clearImage();
});
analyzeBtn.addEventListener('click', analyzeArtwork);
pdfReportBtn.addEventListener('click', () => generateReport(pdfReportBtn, 'pdf'));
docxReportBtn.addEventListener('click', () => generateReport(docxReportBtn, 'docx'));
analyzeAnotherBtn.addEventListener('click', reset);

// Drag and drop
uploadArea.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadArea.classList.add('dragover');
});

uploadArea.addEventListener('dragleave', () => {
    uploadArea.classList.remove('dragover');
});

uploadArea.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadArea.classList.remove('dragover');

    const files = e.dataTransfer.files;
    if (files.length > 0) {
        handleFile(files[0]);
    }
});

// Functions
function showError(text) {
    errorMessage.textContent = text || '';
    errorMessage.hidden = !text;
}

function handleFileSelect(e) {
    const file = e.target.files[0];
    if (file) {
        handleFile(file);
    }
}

function handleFile(file) {
    if (!file.type.startsWith('image/')) {
        showError('Bitte eine Bilddatei auswählen.');
        return;
    }

    showError(null);
    selectedFile = file;

    // Show preview
    const reader = new FileReader();
    reader.onload = (e) => {
        previewImg.src = e.target.result;
        document.querySelector('.upload-content').style.display = 'none';
        imagePreview.style.display = 'block';
        analyzeBtn.disabled = false;
    };
    reader.readAsDataURL(file);
}

function clearImage() {
    selectedFile = null;
    fileInput.value = '';
    document.querySelector('.upload-content').style.display = 'block';
    imagePreview.style.display = 'none';
    analyzeBtn.disabled = true;
}

async function analyzeArtwork() {
    if (!selectedFile) return;

    showError(null);
    loadingIndicator.style.display = 'block';
    resultsSection.style.display = 'none';
    analyzeBtn.disabled = true;

    try {
        const formData = new FormData();
        formData.append('image', selectedFile);
        formData.append('notes', notesInput.value);

        const data = await api('/api/analyze-image', { method: 'POST', body: formData });
        analysisResult = data.result;
        displayResults(data.result);
    } catch (error) {
        showError(error.message);
    } finally {
        loadingIndicator.style.display = 'none';
        analyzeBtn.disabled = false;
    }
}

function displayResults(result) {
    const setText = (id, text) => { document.getElementById(id).textContent = text; };
    const percent = value => (value * 100).toFixed(0) + ' %';

    // Model status
    const ready = result.model.state === 'ready';
    const modelStatus = document.getElementById('modelStatus');
    modelStatus.className = ready ? 'message ok' : 'message error';
    modelStatus.textContent = ready
        ? `KI-Modell: ${result.model.name}`
        : result.model.state === 'error'
            ? 'Das KI-Modell ist bei diesem Bild fehlgeschlagen. Stil und Künstler sind nicht bestimmt.'
            : 'Das KI-Modell ist nicht verfügbar. Stil und Künstler sind nicht bestimmt.';
    modelStatus.title = result.model.detail || '';

    // Style & Epoch
    const style = result.style_estimation;
    setText('epoch', style ? style.epoch : 'nicht bestimmt');
    setText('style', style ? style.style : 'nicht bestimmt');
    setText('styleConfidence', style ? percent(style.confidence) : 'keine Angabe');

    // Artist Candidates
    const candidates = result.artist_candidates.map(artist => el('div', { class: 'artist-item' },
        el('div', { class: 'artist-name' }, artist.name),
        el('div', { class: 'artist-similarity' }, percent(artist.similarity))
    ));
    document.getElementById('artistList').replaceChildren(
        ...(candidates.length ? candidates : [el('p', {}, 'Kein belastbarer Kandidat')])
    );

    // Authenticity
    const authScore = result.authenticity_score;
    const authCircle = document.getElementById('authenticityCircle');
    authCircle.hidden = authScore === null;
    authCircle.classList.remove('high', 'medium', 'low');
    if (authScore !== null) {
        setText('authenticityScore', authScore);
        authCircle.classList.add(authScore >= 80 ? 'high' : authScore >= 60 ? 'medium' : 'low');
    }
    setText('authenticityNote', (authScore === null ? 'Nicht bewertet. ' : '') + 'Signatur ungeprüft.');

    // Condition
    setBadge('craquele', result.condition.craquele);
    setBadge('yellowing', result.condition.yellowing);
    setBadge('stains', result.condition.stains);
    setText('damageScore', percent(result.condition.damage_score));
    setText('conditionNotes', result.condition.notes);

    // Valuation
    const value = result.valuation;
    const open = value.status === 'open';
    setText('valueLabel', open ? '' : 'Geschätzter Marktwert');
    setText('estimatedValue', open ? 'Marktwert offen' : money(Math.round(value.estimated_value)));
    document.getElementById('estimatedValue').className = open ? 'value-large open' : 'value-large';
    setText('valueRange', open ? '' : `${money(Math.round(value.min))} bis ${money(Math.round(value.max))}`);

    const labels = { low: 'niedrig', medium: 'mittel', high: 'hoch' };
    const confBadge = document.getElementById('valuationConfidence');
    confBadge.hidden = open;
    confBadge.textContent = open ? '' : `Konfidenz ${labels[value.confidence]}`;
    confBadge.className = value.confidence || '';
    setText('valuationRationale', value.rationale);

    // Show results
    resultsSection.style.display = 'block';
    resultsSection.scrollIntoView({ behavior: 'smooth' });
}

function setBadge(elementId, value) {
    const element = document.getElementById(elementId);
    element.textContent = value ? 'auffällig' : 'unauffällig';
    element.className = 'badge ' + (value ? 'yes' : 'no');
}

// Uses the stored analysis, so the report always matches the page
async function generateReport(button, format) {
    if (!analysisResult) return;

    showError(null);
    button.disabled = true;
    try {
        const report = await api(
            `/api/analyses/${analysisResult.analysis_id}/report?format=${format}`, { method: 'POST' }
        );
        el('a', { href: API_BASE_URL + report.download_url, download: '' }).click();
    } catch (error) {
        showError(error.message);
        errorMessage.scrollIntoView({ behavior: 'smooth' });
    } finally {
        button.disabled = false;
    }
}

function reset() {
    clearImage();
    showError(null);
    notesInput.value = '';
    resultsSection.style.display = 'none';
    analysisResult = null;
    window.scrollTo({ top: 0, behavior: 'smooth' });
}
