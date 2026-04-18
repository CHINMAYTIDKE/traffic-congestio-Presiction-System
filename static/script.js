document.addEventListener('DOMContentLoaded', () => {

    // --- Interactive Forms ---
    const form = document.getElementById('predictionForm');
    const submitBtn = document.getElementById('submitBtn');

    if (form) {
        form.addEventListener('submit', () => {
            submitBtn.classList.add('btn-loading');
        });
    }

    // --- Upload Button ---
    const uploadBtn = document.getElementById('uploadBtn');
    const fileInput = document.querySelector('.file-input');
    if (uploadBtn && fileInput) {
        uploadBtn.addEventListener('click', (e) => {
            if (fileInput.files.length > 0) {
                uploadBtn.classList.add('btn-loading');
            }
        });
    }

    // --- Training Logic ---
    const trainBtn = document.getElementById('trainBtn');
    if (trainBtn) {
        trainBtn.addEventListener('click', async () => {
            const filename = trainBtn.getAttribute('data-filename');
            
            document.getElementById('trainingProgress').style.display = 'block';
            trainBtn.style.display = 'none';

            try {
                const response = await fetch('/train', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({filename: filename})
                });
                const result = await response.json();
                
                document.getElementById('trainingProgress').style.display = 'none';
                
                if (result.success) {
                    const m = result.metrics;
                    document.getElementById('metricsSection').style.display = 'flex';
                    // Optional fallback for styling
                    document.getElementById('metricsSection').style.flexWrap = 'wrap';
                    document.getElementById('metricsSection').style.gap = '1.5rem';

                    document.getElementById('valAcc').innerText = (m.accuracy * 100).toFixed(1) + '%';
                    document.getElementById('valPrec').innerText = (m.precision * 100).toFixed(1) + '%';
                    document.getElementById('valRec').innerText = (m.recall * 100).toFixed(1) + '%';
                    document.getElementById('valF1').innerText = (m.f1_score * 100).toFixed(1) + '%';

                    // Extrapolate Insights
                    const fiCtx = document.getElementById('featureImportanceChart').getContext('2d');
                    const fiLabels = Object.keys(m.feature_importance);
                    const fiData = Object.values(m.feature_importance);
                    new Chart(fiCtx, {
                        type: 'bar',
                        data: {
                            labels: fiLabels,
                            datasets: [{
                                label: 'Importance Score',
                                data: fiData,
                                backgroundColor: 'rgba(16, 185, 129, 0.7)',
                                borderColor: '#10b981',
                                borderWidth: 1,
                                borderRadius: 4
                            }]
                        },
                        options: { indexAxis: 'y', responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } }
                    });

                    // Render Confusion Matrix
                    const cmContainer = document.getElementById('confusionMatrixContainer');
                    let tableHTML = '<table class="preview-table" style="text-align:center;"><thead><tr><th>Actual \\ Predicted</th>';
                    m.classes.forEach(cls => { tableHTML += `<th>${cls}</th>`; });
                    tableHTML += '</tr></thead><tbody>';
                    
                    m.confusion_matrix.forEach((row, rowIndex) => {
                        tableHTML += `<tr><th style="color:var(--accent-primary); border-right:1px solid rgba(255,255,255,0.05);">${m.classes[rowIndex]}</th>`;
                        row.forEach(val => {
                            tableHTML += `<td>${val}</td>`;
                        });
                        tableHTML += '</tr>';
                    });
                    tableHTML += '</tbody></table>';
                    cmContainer.innerHTML = tableHTML;
                } else {
                    alert('Training failed: ' + result.error);
                    trainBtn.style.display = 'block';
                }
            } catch (e) {
                document.getElementById('trainingProgress').style.display = 'none';
                alert('Connection error during training.');
                trainBtn.style.display = 'block';
            }
        });
    }

    // --- Chart.js Rendering ---
    const statsDataEl = document.getElementById('statsData');
    if (statsDataEl) {
        const statsStr = statsDataEl.innerHTML.trim();
        let stats = null;
        try { stats = JSON.parse(statsStr); } catch(e){}
        
        if (stats) {
            let distChartObj = null;

            // Common dark mode styles for Chart.js
            Chart.defaults.color = '#94a3b8';
            Chart.defaults.borderColor = 'rgba(255, 255, 255, 0.1)';

            const renderDistChart = (col) => {
                const ctx = document.getElementById('distChart').getContext('2d');
                if (distChartObj) distChartObj.destroy();
                
                const data = stats.distributions[col];
                if(!data) {
                    distChartObj = new Chart(ctx, { type: 'bar', data: {labels:[], datasets:[]} });
                    return;
                }
                
                const labels = Object.keys(data);
                const values = Object.values(data);
                
                distChartObj = new Chart(ctx, {
                    type: 'bar',
                    data: {
                        labels: labels,
                        datasets: [{
                            label: 'Count',
                            data: values,
                            backgroundColor: 'rgba(59, 130, 246, 0.7)',
                            borderColor: '#3b82f6',
                            borderWidth: 1,
                            borderRadius: 4
                        }]
                    },
                    options: {
                        responsive: true,
                        maintainAspectRatio: false,
                        plugins: { legend: { display: false } },
                        scales: { y: { beginAtZero: true } }
                    }
                });
            };

            const selector = document.getElementById('distSelector');
            if (selector) {
                stats.columns.forEach(col => {
                    const opt = document.createElement('option');
                    opt.value = col;
                    opt.innerText = col;
                    selector.appendChild(opt);
                });
                selector.addEventListener('change', (e) => renderDistChart(e.target.value));
                if (stats.columns.length > 0) renderDistChart(stats.columns[0]);
            }
        }
    }
});
