
document.addEventListener('DOMContentLoaded', () => {
    // Set up tab switching
    const tabButtons = document.querySelectorAll('.settings-tab');
    const tabPanels = document.querySelectorAll('.settings-panel');
    
    tabButtons.forEach(button => {
        button.addEventListener('click', () => {
            const tabId = button.getAttribute('data-tab');
            
            // Remove active class from all tabs and panels
            tabButtons.forEach(btn => btn.classList.remove('active'));
            tabPanels.forEach(panel => panel.classList.remove('active'));
            
            // Add active class to clicked tab and corresponding panel
            button.classList.add('active');
            document.getElementById(`${tabId}-panel`).classList.add('active');
        });
    });
    
    // Set up range sliders with value display
    const confidenceThreshold = document.getElementById('confidenceThreshold');
    const confidenceValue = document.getElementById('confidenceValue');
    
    if (confidenceThreshold && confidenceValue) {
        confidenceThreshold.addEventListener('input', () => {
            confidenceValue.textContent = confidenceThreshold.value;
        });
    }
    
    const crackSensitivity = document.getElementById('crackSensitivity');
    const crackSensitivityValue = document.getElementById('crackSensitivityValue');
    
    if (crackSensitivity && crackSensitivityValue) {
        crackSensitivity.addEventListener('input', () => {
            crackSensitivityValue.textContent = crackSensitivity.value;
        });
    }
    
    const discolorationSensitivity = document.getElementById('discolorationSensitivity');
    const discolorationSensitivityValue = document.getElementById('discolorationSensitivityValue');
    
    if (discolorationSensitivity && discolorationSensitivityValue) {
        discolorationSensitivity.addEventListener('input', () => {
            discolorationSensitivityValue.textContent = discolorationSensitivity.value;
        });
    }
    
    const moldSensitivity = document.getElementById('moldSensitivity');
    const moldSensitivityValue = document.getElementById('moldSensitivityValue');
    
    if (moldSensitivity && moldSensitivityValue) {
        moldSensitivity.addEventListener('input', () => {
            moldSensitivityValue.textContent = moldSensitivity.value;
        });
    }
    
    const pestSensitivity = document.getElementById('pestSensitivity');
    const pestSensitivityValue = document.getElementById('pestSensitivityValue');
    
    if (pestSensitivity && pestSensitivityValue) {
        pestSensitivity.addEventListener('input', () => {
            pestSensitivityValue.textContent = pestSensitivity.value;
        });
    }
    
    // Set up save buttons
    const saveButtons = document.querySelectorAll('.save-btn');
    saveButtons.forEach(button => {
        button.addEventListener('click', () => {
            // This would typically save the settings to the server
            const panel = button.closest('.settings-panel');
            const panelId = panel.id;
            
            // Show success message
            const originalText = button.textContent;
            button.textContent = 'Saved!';
            button.disabled = true;
            
            setTimeout(() => {
                button.textContent = originalText;
                button.disabled = false;
            }, 2000);
        });
    });
    
    // Set up reset buttons
    const resetButtons = document.querySelectorAll('.reset-btn');
    resetButtons.forEach(button => {
        button.addEventListener('click', () => {
            if (confirm('Are you sure you want to reset to default settings?')) {
                // This would typically reset the settings to default
                const panel = button.closest('.settings-panel');
                const panelId = panel.id;
                
                // Show success message
                const originalText = button.textContent;
                button.textContent = 'Reset!';
                button.disabled = true;
                
                setTimeout(() => {
                    button.textContent = originalText;
                    button.disabled = false;
                }, 2000);
            }
        });
    });
    
    // Set up retrain button
    const retrainBtn = document.querySelector('.retrain-btn');
    if (retrainBtn) {
        retrainBtn.addEventListener('click', () => {
            if (confirm('Are you sure you want to retrain the model? This may take some time.')) {
                // This would typically trigger model retraining
                const originalText = retrainBtn.textContent;
                retrainBtn.textContent = 'Retraining...';
                retrainBtn.disabled = true;
                
                // Simulate retraining process
                setTimeout(() => {
                    retrainBtn.textContent = 'Retraining Complete!';
                    
                    setTimeout(() => {
                        retrainBtn.textContent = originalText;
                        retrainBtn.disabled = false;
                        
                        // Update last trained date
                        const today = new Date();
                        const formattedDate = today.toLocaleDateString();
                        document.getElementById('lastTrained').textContent = formattedDate;
                    }, 2000);
                }, 3000);
            }
        });
    }
});
