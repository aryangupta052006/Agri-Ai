
document.addEventListener('DOMContentLoaded', () => {
    const fileInput = document.getElementById('fileInput');
    const uploadBtn = document.getElementById('uploadBtn');
    const uploadArea = document.getElementById('uploadArea');
    const imagePreviewContainer = document.getElementById('imagePreviewContainer');
    const imagePreviewGrid = document.getElementById('imagePreviewGrid');
    const analyzeBtn = document.getElementById('analyzeBtn');
    const analysisResults = document.getElementById('analysisResults');
    const resultsContainer = document.getElementById('resultsContainer');
    
    const selectedFiles = [];
    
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
    
    analyzeBtn.addEventListener('click', analyzeAllFiles);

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

    function handleFiles(e) {
        const files = e.target.files;
        if (files.length === 0) return;
        
        // Clear previous selections
        selectedFiles.length = 0;
        imagePreviewGrid.innerHTML = '';
        
        // Process each file
        Array.from(files).forEach(file => {
            if (file.type.startsWith('image/')) {
                selectedFiles.push(file);
                
                // Create preview
                const reader = new FileReader();
                reader.onload = (e) => {
                    const previewItem = document.createElement('div');
                    previewItem.className = 'preview-item';
                    previewItem.innerHTML = `
                        <img src="${e.target.result}" alt="${file.name}">
                        <button class="preview-remove" data-index="${selectedFiles.length - 1}">&times;</button>
                    `;
                    imagePreviewGrid.appendChild(previewItem);
                    
                    // Add remove event listener
                    const removeBtn = previewItem.querySelector('.preview-remove');
                    removeBtn.addEventListener('click', () => removeFile(selectedFiles.length - 1));
                };
                reader.readAsDataURL(file);
            }
        });
        
        // Show preview container
        if (selectedFiles.length > 0) {
            imagePreviewContainer.style.display = 'block';
        }
    }

    function removeFile(index) {
        selectedFiles.splice(index, 1);
        
        // Rebuild preview
        imagePreviewGrid.innerHTML = '';
        selectedFiles.forEach((file, i) => {
            const reader = new FileReader();
            reader.onload = (e) => {
                const previewItem = document.createElement('div');
                previewItem.className = 'preview-item';
                previewItem.innerHTML = `
                    <img src="${e.target.result}" alt="${file.name}">
                    <button class="preview-remove" data-index="${i}">&times;</button>
                `;
                imagePreviewGrid.appendChild(previewItem);
                
                // Add remove event listener
                const removeBtn = previewItem.querySelector('.preview-remove');
                removeBtn.addEventListener('click', () => removeFile(i));
            };
            reader.readAsDataURL(file);
        });
        
        // Hide preview container if no files
        if (selectedFiles.length === 0) {
            imagePreviewContainer.style.display = 'none';
        }
    }

    async function analyzeAllFiles() {
        if (selectedFiles.length === 0) return;
        
        // Show loading state
        analyzeBtn.textContent = 'Analyzing...';
        analyzeBtn.disabled = true;
        resultsContainer.innerHTML = '<div class="loading-indicator">Processing images...</div>';
        analysisResults.style.display = 'block';
        
        // Process each file
        const results = [];
        for (const file of selectedFiles) {
            try {
                const formData = new FormData();
                formData.append('file', file);
                
                const response = await fetch('/api/predict', {
                    method: 'POST',
                    body: formData,
                });

                if (!response.ok) {
                    throw new Error(`HTTP error! status: ${response.status}`);
                }

                const result = await response.json();
                results.push({
                    file: file,
                    result: result
                });
            } catch (error) {
                console.error('Error analyzing file:', error);
                results.push({
                    file: file,
                    result: null,
                    error: error.message
                });
            }
        }
        
        // Display results
        displayResults(results);
        
        // Reset button
        analyzeBtn.textContent = 'Analyze All Images';
        analyzeBtn.disabled = false;
    }

    function displayResults(results) {
        resultsContainer.innerHTML = '';
        
        results.forEach(({ file, result, error }) => {
            const resultItem = document.createElement('div');
            resultItem.className = 'result-item';
            
            if (error) {
                resultItem.innerHTML = `
                    <div class="result-error">
                        <h4>${file.name}</h4>
                        <p>Error: ${error}</p>
                    </div>
                `;
            } else {
                const reader = new FileReader();
                reader.onload = (e) => {
                    const prediction = result.prediction;
                    const damages = result.damage_counts;
                    
                    resultItem.innerHTML = `
                        <div class="result-image">
                            <img src="${e.target.result}" alt="${file.name}">
                        </div>
                        <div class="result-details">
                            <div class="result-class">${prediction.predicted_class.replace(/_/g, ' ').replace(/\w/g, l => l.toUpperCase())}</div>
                            <div class="result-confidence">
                                <span>Confidence:</span>
                                <div class="confidence-bar">
                                    <div class="confidence-fill" style="width: ${prediction.confidence * 100}%"></div>
                                </div>
                                <span>${(prediction.confidence * 100).toFixed(1)}%</span>
                            </div>
                            <div class="result-damage">
                                ${Object.entries(damages).map(([key, value]) => 
                                    `<span class="damage-tag">${key.replace(/_/g, ' ')}: ${value}</span>`
                                ).join('')}
                            </div>
                        </div>
                    `;
                };
                reader.readAsDataURL(file);
            }
            
            resultsContainer.appendChild(resultItem);
        });
    }
});
