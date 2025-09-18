
document.addEventListener('DOMContentLoaded', () => {
    const fileInput = document.getElementById('fileInput');
    const uploadBtn = document.getElementById('uploadBtn');
    const uploadArea = document.getElementById('uploadArea');
    const imagePreviewSection = document.getElementById('imagePreview');
    const previewImage = document.getElementById('previewImage');
    const analysisSection = document.getElementById('analysisSection');
    const predictedClass = document.getElementById('predictedClass');
    const confidenceScore = document.getElementById('confidenceScore');
    const damageList = document.getElementById('damageList');
    
    // Load dashboard statistics
    loadDashboardStats();
    loadDamageDistribution();
    loadAccuracyOverTime();
    loadAnalysisHistory();

    // Handle file selection and drag-and-drop
    uploadBtn.addEventListener('click', () => fileInput.click());
    
    // Drag and drop events
    ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
        uploadArea.addEventListener(eventName, preventDefaults, false);
    });

    ['dragenter', 'dragover'].forEach(eventName => {
        uploadArea.addEventListener(eventName, highlight, false);
    });

    ['dragleave', 'drop'].forEach(eventName => {
        uploadArea.addEventListener(eventName, unhighlight, false);
    });

    uploadArea.addEventListener('drop', handleDrop, false);
    fileInput.addEventListener('change', handleFiles, false);

    function preventDefaults(e) {
        e.preventDefault();
        e.stopPropagation();
    }

    function highlight() {
        uploadArea.classList.add('highlight');
    }

    function unhighlight() {
        uploadArea.classList.remove('highlight');
    }

    function handleDrop(e) {
        const dt = e.dataTransfer;
        const files = dt.files;
        handleFiles({ target: { files: files } });
    }

    // Main function to handle file upload and prediction
    async function handleFiles(e) {
        const files = e.target.files;
        if (files.length === 0) return;

        // Reset previous analysis
        analysisSection.style.display = 'none';
        imagePreviewSection.style.display = 'none';
        
        // Only process the first file for simplicity
        const file = files[0];
        
        // Show image preview
        const reader = new FileReader();
        reader.onload = (e) => {
            previewImage.src = e.target.result;
            imagePreviewSection.style.display = 'block';
        };
        reader.readAsDataURL(file);

        // Upload the file to the server and get prediction
        const formData = new FormData();
        formData.append('file', file);
        
        try {
            // Show a loading indicator
            predictedClass.textContent = 'Analyzing...';
            confidenceScore.textContent = '';
            damageList.innerHTML = '';
            analysisSection.style.display = 'block';

            const response = await fetch('/api/predict', {
                method: 'POST',
                body: formData,
            });

            if (!response.ok) {
                throw new Error(`HTTP error! status: ${response.status}`);
            }

            const result = await response.json();
            
            // Display prediction and confidence
            const prediction = result.prediction;
            predictedClass.textContent = prediction.predicted_class.replace(/_/g, ' ').replace(/\w/g, l => l.toUpperCase());
            confidenceScore.textContent = `${(prediction.confidence * 100).toFixed(2)}%`;

            // Display damage breakdown
            damageList.innerHTML = '';
            const damages = result.damage_counts;
            for (const [key, value] of Object.entries(damages)) {
                const damageItem = document.createElement('div');
                damageItem.className = 'damage-item';
                damageItem.innerHTML = `
                    <div class="label">${key.replace(/_/g, ' ').replace(/\w/g, l => l.toUpperCase())}</div>
                    <div class="value">${value}</div>
                `;
                damageList.appendChild(damageItem);
            }
            
            // Update dashboard stats
            loadDashboardStats();
            loadDamageDistribution();
            loadAccuracyOverTime();
            loadAnalysisHistory();
            
        } catch (error) {
            console.error('Error:', error);
            predictedClass.textContent = 'Error during analysis.';
            confidenceScore.textContent = '';
            damageList.innerHTML = '';
        }
    }

    // Sidebar toggle
    const menuToggle = document.getElementById('menuToggle');
    const sidebar = document.getElementById('sidebar');

    if (menuToggle && sidebar) {
        menuToggle.addEventListener('click', () => {
            sidebar.classList.toggle('collapsed');
        });
    }

    // Load dashboard statistics
    async function loadDashboardStats() {
        try {
            const response = await fetch('/api/dashboard-stats');
            if (!response.ok) throw new Error('Failed to load dashboard stats');
            
            const stats = await response.json();
            
            // Update dashboard cards
            document.getElementById('totalSeeds').textContent = stats.total_seeds;
            
            const damagedPercentage = stats.total_seeds > 0 
                ? ((stats.damaged_seeds / stats.total_seeds) * 100).toFixed(1) 
                : 0;
            document.getElementById('damagedSeeds').textContent = `${damagedPercentage}%`;
            
            const accuracyPercentage = (stats.avg_confidence * 100).toFixed(1);
            document.getElementById('detectionAccuracy').textContent = `${accuracyPercentage}%`;
            
            document.getElementById('pestInfestations').textContent = stats.pest_infestations;
        } catch (error) {
            console.error('Error loading dashboard stats:', error);
        }
    }

    // Load damage distribution chart
    async function loadDamageDistribution() {
        try {
            const response = await fetch('/api/damage-distribution');
            if (!response.ok) throw new Error('Failed to load damage distribution');
            
            const distribution = await response.json();
            
            // Prepare data for chart
            const labels = Object.keys(distribution).map(key => 
                key.replace(/_/g, ' ').replace(/\w/g, l => l.toUpperCase())
            );
            const data = Object.values(distribution);
            
            // Update chart
            const ctx = document.getElementById('damageChart');
            
            // Check if chart already exists
            let chart = Chart.getChart(ctx);
            if (chart) {
                chart.data.labels = labels;
                chart.data.datasets[0].data = data;
                chart.update();
            } else {
                chart = new Chart(ctx, {
                    type: 'pie',
                    data: {
                        labels: labels,
                        datasets: [{
                            data: data,
                            backgroundColor: ['#28a745', '#ffc107', '#fd7e14', '#17a2b8', '#dc3545'],
                        }]
                    },
                    options: {
                        responsive: true,
                        plugins: {
                            legend: {
                                position: 'top',
                                labels: {
                                    color: '#f8fafc'
                                }
                            },
                            tooltip: {
                                callbacks: {
                                    label: function(context) {
                                        let label = context.label || '';
                                        if (label) {
                                            label += ': ';
                                        }
                                        if (context.parsed !== null) {
                                            label += context.parsed + ' samples';
                                        }
                                        return label;
                                    }
                                }
                            }
                        }
                    }
                });
            }
        } catch (error) {
            console.error('Error loading damage distribution:', error);
        }
    }

    // Load accuracy over time chart
    async function loadAccuracyOverTime() {
        try {
            const response = await fetch('/api/accuracy-over-time');
            if (!response.ok) throw new Error('Failed to load accuracy over time');
            
            const accuracyData = await response.json();
            
            // Update chart
            const ctx = document.getElementById('accuracyChart');
            
            // Check if chart already exists
            let chart = Chart.getChart(ctx);
            if (chart) {
                chart.data.labels = accuracyData.dates;
                chart.data.datasets[0].data = accuracyData.accuracies.map(acc => acc * 100);
                chart.update();
            } else {
                chart = new Chart(ctx, {
                    type: 'line',
                    data: {
                        labels: accuracyData.dates,
                        datasets: [{
                            label: 'Detection Accuracy',
                            data: accuracyData.accuracies.map(acc => acc * 100),
                            borderColor: '#4b88ff',
                            tension: 0.3,
                            fill: false
                        }]
                    },
                    options: {
                        responsive: true,
                        scales: {
                            y: {
                                beginAtZero: false,
                                title: {
                                    display: true,
                                    text: 'Accuracy (%)',
                                    color: '#f8fafc'
                                },
                                ticks: {
                                    color: '#f8fafc',
                                    callback: function(value) {
                                        return value + '%';
                                    }
                                }
                            },
                            x: {
                                grid: {
                                    color: 'rgba(255, 255, 255, 0.1)'
                                },
                                ticks: {
                                    color: '#f8fafc'
                                }
                            }
                        },
                        plugins: {
                            legend: {
                                labels: {
                                    color: '#f8fafc'
                                }
                            }
                        }
                    }
                });
            }
        } catch (error) {
            console.error('Error loading accuracy over time:', error);
        }
    }

    // Load analysis history table
    async function loadAnalysisHistory() {
        try {
            const response = await fetch('/api/analysis-history');
            if (!response.ok) throw new Error('Failed to load analysis history');
            
            const history = await response.json();
            
            // Clear existing table rows
            const tableBody = document.getElementById('analysisTableBody');
            tableBody.innerHTML = '';
            
            // Add new rows
            history.forEach(record => {
                const row = document.createElement('tr');
                
                // Format date
                const date = new Date(record.timestamp);
                const formattedDate = date.toLocaleDateString();
                
                row.innerHTML = `
                    <td>#${record.id.toString().padStart(3, '0')}</td>
                    <td><img src="/uploads/${record.filename}" alt="Seed sample" width="50"></td>
                    <td>${record.predicted_class.replace(/_/g, ' ').replace(/\w/g, l => l.toUpperCase())}</td>
                    <td>${(record.confidence * 100).toFixed(1)}%</td>
                    <td>${record.cracks.toFixed(2)}</td>
                    <td>${record.discoloration.toFixed(2)}</td>
                    <td>${record.mold.toFixed(2)}</td>
                    <td>${record.pest_holes}</td>
                    <td>${formattedDate}</td>
                    <td><button class="action-btn" data-id="${record.id}">View</button></td>
                `;
                
                tableBody.appendChild(row);
            });
        } catch (error) {
            console.error('Error loading analysis history:', error);
        }
    }

    // Add fade-in animation to elements when they come into view
    const observerOptions = {
        root: null,
        rootMargin: '0px',
        threshold: 0.1
    };

    const observer = new IntersectionObserver((entries) => {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                entry.target.classList.add('fade-in');
            }
        });
    }, observerOptions);

    document.querySelectorAll('.card, .upload-section, .analysis-section, .results-section, .charts-section, .table-container').forEach(el => {
        observer.observe(el);
    });
});
