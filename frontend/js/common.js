// Common utilities and functions for the portal

const API_BASE = (() => {
    if (window.location.protocol === "file:") {
        return "http://127.0.0.1:8000";
    }
    if (window.location.port && window.location.port !== "8000") {
        const host = window.location.hostname;
        const targetHost = (!host || host === "localhost" || host === "::1" || host === "[::1]") ? "127.0.0.1" : host;
        return `${window.location.protocol}//${targetHost}:8000`;
    }
    return ""; // Relative to host when served directly by FastAPI
})();

async function safeParseJson(res) {
    const text = await res.text();
    if (!text) return {};
    try {
        return JSON.parse(text);
    } catch {
        return { detail: `Unexpected server response (HTTP ${res.status}).` };
    }
}

// Token Management
function setToken(token, role, user) {
    localStorage.setItem("token", token);
    localStorage.setItem("role", role);
    localStorage.setItem("user", JSON.stringify(user));
}

function getToken() {
    return localStorage.getItem("token");
}

function getRole() {
    return localStorage.getItem("role");
}

function getUser() {
    const user = localStorage.getItem("user");
    return user ? JSON.parse(user) : null;
}

function clearAuth() {
    localStorage.removeItem("token");
    localStorage.removeItem("role");
    localStorage.removeItem("user");
}

// Check auth and redirect if needed
function checkAuth(requiredRole) {
    const token = getToken();
    const role = getRole();
    
    if (!token || !role) {
        clearAuth();
        window.location.href = "index.html";
        return null;
    }
    
    if (requiredRole && role !== requiredRole) {
        if (role === "admin") {
            window.location.href = "admin.html";
        } else {
            window.location.href = "student.html";
        }
        return null;
    }
    
    return { token, role, user: getUser() };
}

// Display beautiful alerts (toast notifications)
function showToast(message, type = "success") {
    // Check if toast container exists, if not, create it
    let container = document.getElementById("toast-container");
    if (!container) {
        container = document.createElement("div");
        container.id = "toast-container";
        container.className = "fixed bottom-5 right-5 z-50 flex flex-col gap-3 max-w-sm w-full";
        document.body.appendChild(container);
    }
    
    const toast = document.createElement("div");
    
    let bgClass = "bg-emerald-500/90 border-emerald-500";
    let glowClass = "shadow-[0_0_15px_rgba(16,185,129,0.4)]";
    let icon = `<svg class="w-6 h-6 text-white" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z"></path></svg>`;
    
    if (type === "error") {
        bgClass = "bg-rose-500/90 border-rose-500";
        glowClass = "shadow-[0_0_15px_rgba(244,63,94,0.4)]";
        icon = `<svg class="w-6 h-6 text-white" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z"></path></svg>`;
    } else if (type === "info") {
        bgClass = "bg-cyan-500/90 border-cyan-500";
        glowClass = "shadow-[0_0_15px_rgba(6,182,212,0.4)]";
        icon = `<svg class="w-6 h-6 text-white" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M13 16h-1v-4h-1m1-4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z"></path></svg>`;
    }
    
    toast.className = `glass-panel ${bgClass} border p-4 rounded-xl flex items-start gap-3 transition-all duration-300 transform translate-y-5 opacity-0 ${glowClass}`;
    toast.innerHTML = `
        <div class="flex-shrink-0">${icon}</div>
        <div class="flex-grow text-white font-medium text-sm leading-tight">${message}</div>
        <button class="flex-shrink-0 text-white/70 hover:text-white transition-colors" onclick="this.parentElement.remove()">
            <svg class="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M6 18L18 6M6 6l12 12"></path></svg>
        </button>
    `;
    
    container.appendChild(toast);
    
    // Animate in
    setTimeout(() => {
        toast.classList.remove("translate-y-5", "opacity-0");
    }, 10);
    
    // Auto dismiss after 4 seconds
    setTimeout(() => {
        toast.classList.add("opacity-0", "translate-y-2");
        setTimeout(() => toast.remove(), 300);
    }, 4500);
}

// Fetch a JWT-protected student photo and bind it to an <img> element
async function loadAuthenticatedPhoto(url, token, imgEl) {
    if (!imgEl) return false;
    try {
        const res = await fetch(url, {
            headers: { "Authorization": `Bearer ${token}` }
        });
        if (!res.ok) return false;
        const blob = await res.blob();
        const objectUrl = URL.createObjectURL(blob);
        imgEl.src = objectUrl;
        imgEl.classList.remove("hidden");
        return true;
    } catch {
        return false;
    }
}
