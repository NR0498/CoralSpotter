'use strict';
// Clerk sign-in for the cloud build (CONFIG.cloud). Inert in local api mode and in plain browser mode.
// Clerk script tags differ between Clerk SDK versions, so the build passes the exact URL from the Clerk
// Dashboard (CONFIG.cloud.clerkScriptUrl) instead of guessing one here.

window.Auth = (() => {
  const state = { user: null, role: null, me: null, ready: null, listeners: [] };
  // Resolves once ClerkJS has loaded. Token requests wait on this, not on `ready`: start() itself asks for a
  // token (via /me), so waiting on `ready` there would deadlock.
  let clerkLoaded;
  const clerkReady = new Promise((resolve) => { clerkLoaded = resolve; });

  function loadScript(src, attrs = {}) {
    return new Promise((resolve, reject) => {
      const script = Object.assign(document.createElement('script'), { src, async: true, crossOrigin: 'anonymous' });
      Object.entries(attrs).forEach(([k, v]) => script.setAttribute(k, v));
      script.onload = resolve;
      script.onerror = () => reject(new Error('Could not load the sign-in service'));
      document.head.append(script);
    });
  }

  async function refreshRole() {
    state.role = null;
    state.me = null;
    if (!state.user) return;
    try {
      state.me = await contribApi('/me');
      state.role = state.me.role;
    } catch (error) {
      state.role = 'contributor';
    }
  }

  function render() {
    const area = $('#auth-area');
    if (!area) return;
    if (!CLOUD) { area.hidden = true; return; }
    area.hidden = false;
    if (!state.user) {
      area.innerHTML = '<button class="btn small" id="sign-in" type="button">Sign in</button>';
      $('#sign-in').addEventListener('click', () => window.Clerk.openSignIn({}));
    } else {
      const name = state.user.firstName || state.user.username || state.user.primaryEmailAddress?.emailAddress || 'Signed in';
      const quota = state.me ? `${state.me.contributions_today}/${state.me.daily_limit} contributions today` : '';
      area.innerHTML = `<span class="chip ${state.role === 'reviewer' ? 'ok' : ''}" title="${esc(quota)}">${esc(name)} · ${esc(state.role || '…')}</span>
        <button class="ghost small" id="sign-out" type="button">Sign out</button>`;
      $('#sign-out').addEventListener('click', () => window.Clerk.signOut());
    }
  }

  async function changed() {
    state.user = window.Clerk?.user || null;
    await refreshRole();
    render();
    applyContributionVisibility();
    state.listeners.forEach((fn) => fn());
  }

  async function start() {
    if (!CLOUD) return;
    const { clerkPublishableKey, clerkScriptUrl } = CONFIG.cloud;
    render();
    // Clerk Core 3 (@clerk/clerk-js@6+) splits UI components into @clerk/ui.
    const loadsCore3 = /@clerk\/clerk-js@([6-9]|\d{2,})/.test(clerkScriptUrl);
    const scripts = [loadScript(clerkScriptUrl, { 'data-clerk-publishable-key': clerkPublishableKey })];
    if (loadsCore3) {
      const uiUrl = `${new URL(clerkScriptUrl).origin}/npm/@clerk/ui@1/dist/ui.browser.js`;
      scripts.push(loadScript(uiUrl, { 'data-clerk-publishable-key': clerkPublishableKey }));
    }
    await Promise.all(scripts);
    await window.Clerk.load(window.__internal_ClerkUICtor ? { ui: { ClerkUI: window.__internal_ClerkUICtor } } : undefined);
    clerkLoaded();
    window.Clerk.addListener(() => { if ((window.Clerk.user?.id || null) !== (state.user?.id || null)) changed(); });
    await changed();
  }

  state.ready = start().catch((error) => {
    clerkLoaded();   // let pending token requests resolve (to null) instead of waiting forever
    const area = $('#auth-area');
    if (area) { area.hidden = false; area.innerHTML = `<span class="chip" title="${esc(error.message)}">sign-in unavailable</span>`; }
  });

  return {
    get user() { return state.user; },
    get role() { return state.role; },
    get me() { return state.me; },
    ready: state.ready,
    onChange(fn) { state.listeners.push(fn); },
    async token() {
      if (!CLOUD) return null;
      await clerkReady;
      return window.Clerk?.session ? window.Clerk.session.getToken() : null;
    },
  };
})();
