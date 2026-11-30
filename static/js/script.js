// script.js

let selectedType = "";

function selectType(type) {
    selectedType = type;

    // Remove selected class from all cards
    document.querySelectorAll('.type-card').forEach(card => {
        card.classList.remove('selected');
    });

    // Add selected class to clicked card
    event.currentTarget.classList.add('selected');

    // Show start button
    document.getElementById('selected-type').style.display = 'block';
    document.getElementById('type-name').innerText = type;
}

function startInterview() {
    if (!selectedType) {
        alert('Please select an interview type first!');
        return;
    }

    // Show loading state
    const btn = document.querySelector('.start-btn');
    btn.innerText = '⏳ Preparing Interview...';
    btn.disabled = true;

    // Call backend to start interview
    fetch('/start_interview', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json'
        },
        body: JSON.stringify({
            interview_type: selectedType
        })
    })
    .then(res => res.json())
    .then(data => {
        if (data.success) {
            // Redirect to interview page
            window.location.href = '/interview?type=' + encodeURIComponent(selectedType);
        } else {
            alert('Failed to start interview. Please try again.');
            btn.innerText = 'Start Interview 🚀';
            btn.disabled = false;
        }
    })
    .catch(err => {
        console.error('Error:', err);
        alert('Something went wrong. Please try again.');
        btn.innerText = 'Start Interview 🚀';
        btn.disabled = false;
    });
}