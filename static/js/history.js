
document.addEventListener('DOMContentLoaded', () => {
    // Load history data
    loadHistoryData();
    
    // Set up search and filters
    const searchInput = document.getElementById('searchInput');
    const classFilter = document.getElementById('classFilter');
    const dateFilter = document.getElementById('dateFilter');
    const filterApplyBtn = document.querySelector('.filter-apply-btn');
    const refreshBtn = document.querySelector('.action-btn:nth-child(1)');
    const exportBtn = document.querySelector('.action-btn:nth-child(2)');
    
    filterApplyBtn.addEventListener('click', loadHistoryData);
    refreshBtn.addEventListener('click', loadHistoryData);
    exportBtn.addEventListener('click', exportHistory);
    
    // Pagination
    const prevPageBtn = document.getElementById('prevPageBtn');
    const nextPageBtn = document.getElementById('nextPageBtn');
    const pageInfo = document.getElementById('pageInfo');
    
    let currentPage = 1;
    const itemsPerPage = 10;
    let filteredData = [];
    
    prevPageBtn.addEventListener('click', () => {
        if (currentPage > 1) {
            currentPage--;
            updatePagination();
            renderTable();
        }
    });
    
    nextPageBtn.addEventListener('click', () => {
        const totalPages = Math.ceil(filteredData.length / itemsPerPage);
        if (currentPage < totalPages) {
            currentPage++;
            updatePagination();
            renderTable();
        }
    });
    
    // Detail modal
    const detailModal = document.getElementById('detailModal');
    const modalClose = document.getElementById('modalClose');
    const modalCloseBtn = document.getElementById('modalCloseBtn');
    const modalDeleteBtn = document.getElementById('modalDeleteBtn');
    
    modalClose.addEventListener('click', closeModal);
    modalCloseBtn.addEventListener('click', closeModal);
    
    // Close modal when clicking outside
    window.addEventListener('click', (e) => {
        if (e.target === detailModal) {
            closeModal();
        }
    });
    
    async function loadHistoryData() {
        try {
            const response = await fetch('/api/analysis-history');
            if (!response.ok) throw new Error('Failed to load history data');
            
            let historyData = await response.json();
            
            // Apply filters
            const searchTerm = searchInput.value.toLowerCase();
            const classValue = classFilter.value;
            const dateValue = dateFilter.value;
            
            if (searchTerm) {
                historyData = historyData.filter(item => 
                    item.filename.toLowerCase().includes(searchTerm) ||
                    item.predicted_class.toLowerCase().includes(searchTerm)
                );
            }
            
            if (classValue) {
                historyData = historyData.filter(item => 
                    item.predicted_class === classValue
                );
            }
            
            if (dateValue) {
                const today = new Date();
                today.setHours(0, 0, 0, 0);
                
                if (dateValue === 'today') {
                    historyData = historyData.filter(item => {
                        const itemDate = new Date(item.timestamp);
                        return itemDate >= today;
                    });
                } else if (dateValue === 'week') {
                    const weekAgo = new Date(today);
                    weekAgo.setDate(weekAgo.getDate() - 7);
                    historyData = historyData.filter(item => {
                        const itemDate = new Date(item.timestamp);
                        return itemDate >= weekAgo;
                    });
                } else if (dateValue === 'month') {
                    const monthAgo = new Date(today);
                    monthAgo.setMonth(monthAgo.getMonth() - 1);
                    historyData = historyData.filter(item => {
                        const itemDate = new Date(item.timestamp);
                        return itemDate >= monthAgo;
                    });
                }
            }
            
            filteredData = historyData;
            currentPage = 1;
            updatePagination();
            renderTable();
            
        } catch (error) {
            console.error('Error loading history data:', error);
        }
    }
    
    function updatePagination() {
        const totalPages = Math.ceil(filteredData.length / itemsPerPage) || 1;
        
        pageInfo.textContent = `Page ${currentPage} of ${totalPages}`;
        
        prevPageBtn.disabled = currentPage <= 1;
        nextPageBtn.disabled = currentPage >= totalPages;
        
        // Update showing count
        const startItem = (currentPage - 1) * itemsPerPage + 1;
        const endItem = Math.min(currentPage * itemsPerPage, filteredData.length);
        
        document.getElementById('showingCount').textContent = `${startItem}-${endItem}`;
        document.getElementById('totalCount').textContent = filteredData.length;
    }
    
    function renderTable() {
        const tableBody = document.getElementById('historyTableBody');
        tableBody.innerHTML = '';
        
        const start = (currentPage - 1) * itemsPerPage;
        const end = start + itemsPerPage;
        const pageData = filteredData.slice(start, end);
        
        pageData.forEach(record => {
            const row = document.createElement('tr');
            
            // Format date
            const date = new Date(record.timestamp);
            const formattedDate = date.toLocaleDateString() + ' ' + date.toLocaleTimeString();
            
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
                <td><button class="action-btn view-btn" data-id="${record.id}">View</button></td>
            `;
            
            tableBody.appendChild(row);
            
            // Add view button event listener
            const viewBtn = row.querySelector('.view-btn');
            viewBtn.addEventListener('click', () => showDetailModal(record));
        });
    }
    
    function showDetailModal(record) {
        // Format date
        const date = new Date(record.timestamp);
        const formattedDate = date.toLocaleDateString() + ' ' + date.toLocaleTimeString();
        
        // Populate modal with record details
        document.getElementById('detailImage').src = `/uploads/${record.filename}`;
        document.getElementById('detailId').textContent = `#${record.id.toString().padStart(3, '0')}`;
        document.getElementById('detailClass').textContent = record.predicted_class.replace(/_/g, ' ').replace(/\w/g, l => l.toUpperCase());
        document.getElementById('detailConfidence').textContent = `${(record.confidence * 100).toFixed(1)}%`;
        document.getElementById('detailCracks').textContent = record.cracks.toFixed(2);
        document.getElementById('detailDiscoloration').textContent = record.discoloration.toFixed(2);
        document.getElementById('detailMold').textContent = record.mold.toFixed(2);
        document.getElementById('detailPestHoles').textContent = record.pest_holes;
        document.getElementById('detailDate').textContent = formattedDate;
        
        // Set up delete button
        modalDeleteBtn.onclick = () => deleteRecord(record.id);
        
        // Show modal
        detailModal.style.display = 'flex';
    }
    
    function closeModal() {
        detailModal.style.display = 'none';
    }
    
    function deleteRecord(id) {
        if (confirm('Are you sure you want to delete this record?')) {
            // This would typically make a request to a server endpoint to delete the record
            alert(`Delete functionality for record #${id.toString().padStart(3, '0')} would be implemented here`);
            closeModal();
            loadHistoryData(); // Refresh the table
        }
    }
    
    function exportHistory() {
        // This would typically make a request to a server endpoint that exports the data
        alert('Export functionality would be implemented here');
    }
});
