document.body.addEventListener('htmx:responseError', (event) => {
    const status = event.detail.xhr.status;
    const message = status === 404 ? 'This memory no longer exists.'
        : status === 409 ? 'Check the promotion status and available cache slots.'
        : 'Dashboard request failed (HTTP ' + status + ').';
    window.alert(message);
});

document.body.addEventListener('click', (event) => {
    const closeBtn = event.target.closest('[data-close-detail]');
    if (closeBtn) {
        const row = closeBtn.closest('tr');
        if (row) {
            row.innerHTML = '';
        }
    }
});

(function() {
    const toggle = document.getElementById('auto-refresh-toggle');
    const label = document.getElementById('auto-refresh-label');
    const key = 'memory-mcp-auto-refresh';

    // Nothing on this page can refresh: hide the control entirely.
    if (document.querySelectorAll('[data-autorefresh]').length === 0) {
        if (label) label.style.display = 'none';
        return;
    }

    // Load preference
    const saved = localStorage.getItem(key);
    if (saved === 'true') {
        toggle.checked = true;
        startAutoRefresh();
    }

    toggle.addEventListener('change', function() {
        localStorage.setItem(key, this.checked);
        if (this.checked) {
            startAutoRefresh();
        } else {
            stopAutoRefresh();
        }
    });

    let intervalId = null;

    function startAutoRefresh() {
        if (intervalId) return;
        intervalId = setInterval(() => {
            document.querySelectorAll('[data-autorefresh]').forEach((el) => {
                htmx.trigger(el, 'refresh');
            });
        }, 5000);
    }

    function stopAutoRefresh() {
        if (intervalId) {
            clearInterval(intervalId);
            intervalId = null;
        }
    }
})();
