document.addEventListener('DOMContentLoaded', function () {
    const form = document.getElementById('riskInferenceForm');
    const submitBtn = document.getElementById('submitBtn');
    const loadingSpinner = document.getElementById('loadingSpinner');
    const initialStatePanel = document.getElementById('initialStatePanel');
    const resultsPanel = document.getElementById('resultsPanel');
    const errorAlert = document.getElementById('errorAlert');
    
    // UI fields mapping layout references
    const riskLabelField = document.getElementById('riskLabelField');
    const riskBadgeField = document.getElementById('riskBadgeField');
    const probabilityNumericalField = document.getElementById('probabilityNumericalField');
    const probabilityProgressBar = document.getElementById('probabilityProgressBar');

    form.addEventListener('submit', function (event) {
        event.preventDefault();
        errorAlert.classList.add('d-none');
        form.classList.remove('was-validated');

        // Job context data verification logic checks
        const experience = parseInt(document.getElementById('Experience').value) || 0;
        const currentJobYrs = parseInt(document.getElementById('CURRENT_JOB_YRS').value) || 0;
        const currentJobInput = document.getElementById('CURRENT_JOB_YRS');

        if (currentJobYrs > experience) {
            currentJobInput.setCustomValidity('Current position tenure cannot exceed total career experience.');
            currentJobInput.classList.add('is-invalid');
        } else {
            currentJobInput.setCustomValidity('');
            currentJobInput.classList.remove('is-invalid');
        }

        if (!form.checkValidity()) {
            event.stopPropagation();
            form.classList.add('was-validated');
            return;
        }

        // Processing UI updates toggle
        submitBtn.disabled = true;
        loadingSpinner.classList.remove('d-none');
        initialStatePanel.classList.add('d-none');
        resultsPanel.classList.add('d-none');

        // Build precise form dictionary properties payload
        const payload = {
            Income: parseFloat(document.getElementById('Income').value),
            Age: parseInt(document.getElementById('Age').value),
            Experience: experience,
            CURRENT_JOB_YRS: currentJobYrs,
            CURRENT_HOUSE_YRS: parseInt(document.getElementById('CURRENT_HOUSE_YRS').value),
            'Married/Single': document.getElementById('Married/Single').value,
            House_Ownership: document.getElementById('House_Ownership').value,
            Car_Ownership: document.getElementById('Car_Ownership').value,
            Zone: document.getElementById('Zone').value,
            Profession_Category: document.getElementById('Profession_Category').value
        };

        // Network Post request execution processing pipeline
        fetch('/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        })
        .then(response => response.json().then(data => ({ status: response.status, body: data })))
        .then(res => {
            if (res.status !== 200 || !res.body.success) {
                throw new Error(res.body.message || 'Pipeline evaluation execution failure encountered.');
            }
            
            const results = res.body;

            // Apply metric feedback fields parameters mapping UI values assignment 
            riskLabelField.innerText = results.risk_label;
            riskBadgeField.innerText = results.risk_label.toUpperCase();
            riskBadgeField.className = `badge px-4 py-2 fs-6 mt-1 shadow-sm bg-${results.risk_badge}`;
            
            // Set high-visibility typographic numeric text node cleanly
            probabilityNumericalField.innerText = `${results.probability}%`;
            
            // Handle progress bar container width adjustments dynamically
            probabilityProgressBar.style.width = `${results.probability}%`;
            probabilityProgressBar.setAttribute('aria-valuenow', results.probability);

            // Conditional rendering logic for color themes mapping
            if (results.prediction === 1) {
                probabilityProgressBar.className = "progress-bar progress-bar-striped progress-bar-animated bg-danger";
                probabilityNumericalField.className = "fs-4 fw-bold text-danger";
            } else {
                probabilityProgressBar.className = "progress-bar progress-bar-striped progress-bar-animated bg-success";
                probabilityNumericalField.className = "fs-4 fw-bold text-success";
            }

            // Smoothly reveal metrics display panel
            resultsPanel.classList.remove('d-none');
        })
        .catch(error => {
            errorAlert.innerText = error.message || 'Network anomaly encountered during system profiling.';
            errorAlert.classList.remove('d-none');
            initialStatePanel.classList.remove('d-none');
        })
        .finally(() => {
            submitBtn.disabled = false;
            loadingSpinner.classList.add('d-none');
        });
    });
});