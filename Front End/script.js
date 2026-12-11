const dropZone = document.getElementById('dropZone');
const fileInput = document.getElementById('fileInput');
const previewBox = document.getElementById('previewBox');
const previewImg = document.getElementById('previewImg');
const detectBtn = document.getElementById('detectBtn');
const clearBtn = document.getElementById('clearBtn');
const resultsSection = document.getElementById('resultsSection');
const loader = document.getElementById('loader');
const resultsContent = document.getElementById('resultsContent');

let currentFile = null;

// Drag & drop
dropZone.addEventListener('dragover', e => { e.preventDefault(); dropZone.classList.add('drag-over'); });
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag-over'));
dropZone.addEventListener('drop', e => {
  e.preventDefault();
  dropZone.classList.remove('drag-over');
  const file = e.dataTransfer.files[0];
  if (file && file.type.startsWith('image/')) loadPreview(file);
});
dropZone.addEventListener('click', () => fileInput.click());
fileInput.addEventListener('change', () => { if (fileInput.files[0]) loadPreview(fileInput.files[0]); });

function loadPreview(file) {
  currentFile = file;
  previewImg.src = URL.createObjectURL(file);
  dropZone.style.display = 'none';
  previewBox.style.display = 'block';
  resultsSection.style.display = 'none';
  resultsContent.style.display = 'none';
}

clearBtn.addEventListener('click', () => {
  currentFile = null;
  fileInput.value = '';
  previewBox.style.display = 'none';
  dropZone.style.display = 'block';
  resultsSection.style.display = 'none';
});

detectBtn.addEventListener('click', async () => {
  if (!currentFile) return;
  resultsSection.style.display = 'block';
  loader.style.display = 'block';
  resultsContent.style.display = 'none';

  const formData = new FormData();
  formData.append('file', currentFile);

  try {
    const res = await fetch('/upload', { method: 'POST', body: formData });
    if (!res.ok) throw new Error(await res.text());
    const data = await res.json();
    renderResults(data);
  } catch (err) {
    loader.style.display = 'none';
    resultsContent.style.display = 'block';
    document.getElementById('detectionsList').innerHTML =
      `<div class="no-detections">❌ Error: ${err.message}</div>`;
  }
});

function renderResults(data) {
  loader.style.display = 'none';
  resultsContent.style.display = 'block';

  // Stats
  const count = data.results.length;
  const avgConf = count > 0
    ? (data.results.reduce((s, r) => s + r.confidence, 0) / count * 100).toFixed(1)
    : 0;
  document.getElementById('statCount').textContent = count;
  document.getElementById('statConf').textContent = avgConf + '%';
  document.getElementById('statTime').textContent = data.processing_time.toFixed(2) + 's';

  // Images
  if (data.images.detection)    document.getElementById('imgDetection').src    = 'data:image/jpeg;base64,' + data.images.detection;
  if (data.images.segmentation) document.getElementById('imgSegmentation').src = 'data:image/jpeg;base64,' + data.images.segmentation;
  if (data.images.heatmap)      document.getElementById('imgHeatmap').src      = 'data:image/jpeg;base64,' + data.images.heatmap;

  // Detections list
  const list = document.getElementById('detectionsList');
  if (count === 0) {
    list.innerHTML = '<div class="no-detections">No camouflaged objects detected</div>';
  } else {
    list.innerHTML = data.results.map((r, i) => `
      <div class="detection-item">
        <span class="name">🦎 ${r.object_name}</span>
        <span class="conf">${(r.confidence * 100).toFixed(1)}%</span>
      </div>`).join('');
  }
}

// Tabs
document.querySelectorAll('.tab').forEach(tab => {
  tab.addEventListener('click', () => {
    document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
    document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
    tab.classList.add('active');
    document.getElementById('tab-' + tab.dataset.tab).classList.add('active');
  });
});
