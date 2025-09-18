
document.addEventListener('DOMContentLoaded', () => {
    // Load analytics data
    loadAnalyticsData();
    
    // Set up date filters
    const dateFrom = document.getElementById('dateFrom');
    const dateTo = document.getElementById('dateTo');
    const filterApplyBtn = document.querySelector('.filter-apply-btn');
    
    // Set default dates (last 30 days)
    const today = new Date();
    const thirtyDaysAgo = new Date(today);
    thirtyDaysAgo.setDate(today.getDate() - 30);
    
    dateFrom.valueAsDate = thirtyDaysAgo;
    dateTo.valueAsDate = today;
    
    filterApplyBtn.addEventListener('click', () => {
        loadAnalyticsData();
    });
    
    // Export buttons
    const exportCsvBtn = document.querySelector('.export-btn:nth-child(1)');
    const exportPdfBtn = document.querySelector('.export-btn:nth-child(2)');
    
    exportCsvBtn.addEventListener('click', exportToCsv);
    exportPdfBtn.addEventListener('click', exportToPdf);
    
    async function loadAnalyticsData() {
        try {
            // Load summary data
            const summaryResponse = await fetch('/api/dashboard-stats');
            if (!summaryResponse.ok) throw new Error('Failed to load summary data');
            
            const summaryData = await summaryResponse.json();
            
            // Update summary cards
            document.getElementById('totalAnalysis').textContent = summaryData.total_seeds;
            
            const damagedPercentage = summaryData.total_seeds > 0 
                ? ((summaryData.damaged_seeds / summaryData.total_seeds) * 100).toFixed(1) 
                : 0;
            document.getElementById('detectionRate').textContent = `${damagedPercentage}%`;
            
            const accuracyPercentage = (summaryData.avg_confidence * 100).toFixed(1);
            document.getElementById('avgConfidence').textContent = `${accuracyPercentage}%`;
            
            document.getElementById('criticalCases').textContent = summaryData.pest_infestations;
            
            // Load damage distribution
            const distributionResponse = await fetch('/api/damage-distribution');
            if (!distributionResponse.ok) throw new Error('Failed to load damage distribution');
            
            const distributionData = await distributionResponse.json();
            
            // Update damage distribution chart
            const distributionLabels = Object.keys(distributionData).map(key => 
                key.replace(/_/g, ' ').replace(/\w/g, l => l.toUpperCase())
            );
            const distributionValues = Object.values(distributionData);
            
            const damageCtx = document.getElementById('damageDistributionChart');
            new Chart(damageCtx, {
                type: 'pie',
                data: {
                    labels: distributionLabels,
                    datasets: [{
                        data: distributionValues,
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
                                        const total = context.dataset.data.reduce((a, b) => a + b, 0);
                                        const percentage = Math.round((context.parsed / total) * 100);
                                        label += `${context.parsed} (${percentage}%)`;
                                    }
                                    return label;
                                }
                            }
                        }
                    }
                }
            });
            
            // Load accuracy over time
            const accuracyResponse = await fetch('/api/accuracy-over-time');
            if (!accuracyResponse.ok) throw new Error('Failed to load accuracy over time');
            
            const accuracyData = await accuracyResponse.json();
            
            // Update accuracy chart
            const accuracyCtx = document.getElementById('accuracyOverTimeChart');
            new Chart(accuracyCtx, {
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
            
            // Load severity comparison (mock data for now)
            const severityCtx = document.getElementById('severityComparisonChart');
            new Chart(severityCtx, {
                type: 'bar',
                data: {
                    labels: ['Cracks', 'Discoloration', 'Mold', 'Pest Damage'],
                    datasets: [{
                        label: 'Average Severity',
                        data: [3.2, 4.5, 2.8, 5.1],
                        backgroundColor: ['#ffc107', '#fd7e14', '#17a2b8', '#dc3545'],
                    }]
                },
                options: {
                    responsive: true,
                    scales: {
                        y: {
                            beginAtZero: true,
                            title: {
                                display: true,
                                text: 'Severity Score',
                                color: '#f8fafc'
                            },
                            ticks: {
                                color: '#f8fafc'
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
            
            // Load volume by day (mock data for now)
            const volumeCtx = document.getElementById('volumeByDayChart');
            new Chart(volumeCtx, {
                type: 'bar',
                data: {
                    labels: ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'],
                    datasets: [{
                        label: 'Analysis Volume',
                        data: [12, 19, 15, 25, 22, 18, 14],
                        backgroundColor: '#4b88ff',
                    }]
                },
                options: {
                    responsive: true,
                    scales: {
                        y: {
                            beginAtZero: true,
                            title: {
                                display: true,
                                text: 'Number of Analyses',
                                color: '#f8fafc'
                            },
                            ticks: {
                                color: '#f8fafc'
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
            
        } catch (error) {
            console.error('Error loading analytics data:', error);
        }
    }
    
    function exportToCsv() {
        // This would typically make a request to a server endpoint that generates CSV
        alert('CSV export functionality would be implemented here');
    }
    
    function exportToPdf() {
        // This would typically make a request to a server endpoint that generates PDF
        alert('PDF export functionality would be implemented here');
    }
});
