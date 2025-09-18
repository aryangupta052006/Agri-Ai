
document.addEventListener('DOMContentLoaded', () => {
    // Set up search functionality
    const searchInput = document.getElementById('helpSearchInput');
    const helpItems = document.querySelectorAll('.help-item');
    
    searchInput.addEventListener('input', () => {
        const searchTerm = searchInput.value.toLowerCase();
        
        helpItems.forEach(item => {
            const title = item.querySelector('h4').textContent.toLowerCase();
            const content = item.querySelector('p').textContent.toLowerCase();
            
            if (title.includes(searchTerm) || content.includes(searchTerm)) {
                item.style.display = 'block';
            } else {
                item.style.display = 'none';
            }
        });
    });
    
    // Set up read more links
    const readMoreLinks = document.querySelectorAll('.read-more');
    readMoreLinks.forEach(link => {
        link.addEventListener('click', (e) => {
            e.preventDefault();
            alert('This would typically navigate to a detailed help article');
        });
    });
    
    // Set up chat button
    const chatBtn = document.querySelector('.chat-btn');
    if (chatBtn) {
        chatBtn.addEventListener('click', () => {
            alert('Live chat functionality would be implemented here');
        });
    }
});
