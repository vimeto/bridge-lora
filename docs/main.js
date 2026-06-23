// ---------------------------------------------------------------------
// BridgeLoRA paper site — interaction layer
// Theme toggle (persisted), ToC scrollspy, scroll-reveal.
// ---------------------------------------------------------------------

(function () {
  const root = document.documentElement;
  const stored = localStorage.getItem('bl-theme');
  if (stored === 'dark' || (!stored && window.matchMedia('(prefers-color-scheme: dark)').matches)) {
    root.setAttribute('data-theme', 'dark');
  }

  function setIcon() {
    const btn = document.querySelector('.theme-toggle');
    if (!btn) return;
    btn.textContent = root.getAttribute('data-theme') === 'dark' ? '☀' : '☾';
    btn.setAttribute('aria-label', root.getAttribute('data-theme') === 'dark' ? 'Switch to light mode' : 'Switch to dark mode');
  }

  document.addEventListener('DOMContentLoaded', () => {
    setIcon();
    const btn = document.querySelector('.theme-toggle');
    btn?.addEventListener('click', () => {
      const next = root.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
      if (next === 'dark') root.setAttribute('data-theme', 'dark');
      else root.removeAttribute('data-theme');
      localStorage.setItem('bl-theme', next);
      setIcon();
    });

    // --- mobile drawer ---
    const drawer = document.querySelector('.mobile-drawer');
    const navToggle = document.querySelector('.nav-toggle');
    const drawerClose = document.querySelector('.drawer-close');
    const openDrawer = () => {
      drawer?.classList.add('open');
      drawer?.setAttribute('aria-hidden', 'false');
      navToggle?.setAttribute('aria-expanded', 'true');
      document.body.classList.add('drawer-open');
    };
    const closeDrawer = () => {
      drawer?.classList.remove('open');
      drawer?.setAttribute('aria-hidden', 'true');
      navToggle?.setAttribute('aria-expanded', 'false');
      document.body.classList.remove('drawer-open');
    };
    navToggle?.addEventListener('click', () => {
      drawer?.classList.contains('open') ? closeDrawer() : openDrawer();
    });
    drawerClose?.addEventListener('click', closeDrawer);
    drawer?.querySelectorAll('a').forEach(a => a.addEventListener('click', closeDrawer));
    document.addEventListener('keydown', e => { if (e.key === 'Escape') closeDrawer(); });

    // --- scroll reveal ---
    const observer = new IntersectionObserver(
      entries => {
        for (const e of entries) {
          if (e.isIntersecting) {
            e.target.classList.add('in');
            observer.unobserve(e.target);
          }
        }
      },
      { rootMargin: '0px 0px -10% 0px', threshold: 0.05 }
    );
    document.querySelectorAll('.reveal').forEach(el => observer.observe(el));

    // --- ToC scrollspy ---
    // Strategy: on each scroll, find the section whose top edge sits just
    // above an anchor line a third of the way down the viewport. This is
    // robust at section boundaries and matches "what's the user reading".
    const links = Array.from(document.querySelectorAll('.toc__list a'));
    const sections = links
      .map(a => ({ link: a, el: document.querySelector(a.getAttribute('href')) }))
      .filter(s => s.el);

    function spy() {
      const anchor = window.innerHeight * 0.32;
      let current = sections[0];
      for (const s of sections) {
        const top = s.el.getBoundingClientRect().top;
        if (top - anchor <= 0) current = s;
      }
      for (const s of sections) s.link.classList.toggle('active', s === current);
    }

    if (sections.length) {
      spy();
      let pending = false;
      window.addEventListener('scroll', () => {
        if (pending) return;
        pending = true;
        requestAnimationFrame(() => { spy(); pending = false; });
      }, { passive: true });
      window.addEventListener('resize', spy);
    }

    // --- collapsible YouTube video overview ---
    const vToggle = document.querySelector('.video-toggle');
    const vPanel = document.getElementById('video-panel');
    const vFrame = vPanel?.querySelector('.video-panel__frame');
    if (vToggle && vPanel && vFrame) {
      const label = vToggle.querySelector('.video-toggle__label');
      let loaded = false;
      let hideTimer;

      const openVideo = () => {
        clearTimeout(hideTimer);
        if (!loaded) {
          const id = vFrame.dataset.video;
          const iframe = document.createElement('iframe');
          iframe.src = `https://www.youtube-nocookie.com/embed/${id}?rel=0`;
          iframe.title = 'BridgeLoRA video overview';
          iframe.loading = 'lazy';
          iframe.allow = 'accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share';
          iframe.allowFullscreen = true;
          vFrame.appendChild(iframe);
          loaded = true;
        }
        vPanel.hidden = false;
        requestAnimationFrame(() => vPanel.classList.add('open'));
        vToggle.setAttribute('aria-expanded', 'true');
        if (label) label.textContent = 'Hide video';
      };

      const closeVideo = () => {
        vPanel.classList.remove('open');
        vToggle.setAttribute('aria-expanded', 'false');
        if (label) label.textContent = 'Watch the video';
        // after the collapse, hide and reload to stop playback (robust to reduced-motion)
        hideTimer = setTimeout(() => {
          vPanel.hidden = true;
          const iframe = vFrame.querySelector('iframe');
          if (iframe) iframe.src = iframe.src;
        }, 420);
      };

      vToggle.addEventListener('click', () => {
        vToggle.getAttribute('aria-expanded') === 'true' ? closeVideo() : openVideo();
      });
      document.addEventListener('keydown', e => {
        if (e.key === 'Escape' && vToggle.getAttribute('aria-expanded') === 'true') closeVideo();
      });
    }
  });
})();
