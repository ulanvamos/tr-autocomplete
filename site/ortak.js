// Shared by every page. No requests, no storage.
{
  // ---------- Marker strokes: the same shape the app draws ----------
  for (const el of document.querySelectorAll(".band")) {
    const svg = "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 300 60' preserveAspectRatio='none'>" +
      "<path fill='" + getComputedStyle(el).getPropertyValue("--mark").trim() + "' d='M5 7C40 2 90 6 150 3S262 5 296 2L299 12 294 20 300 31 295 41 298 55C250 60 200 54 140 58S50 55 3 59L6 47 0 38 5 27 1 17Z'/>" +
      "<path stroke='#fff' stroke-opacity='.28' stroke-width='2.2' fill='none' d='M8 17C90 13 190 20 292 14M20 43C120 47 200 40 288 45'/></svg>";
    el.style.setProperty("--stroke", 'url("data:image/svg+xml,' + encodeURIComponent(svg) + '")');
  }
  const seen = new IntersectionObserver((entries) => {
    for (const e of entries) if (e.isIntersecting) { e.target.classList.add("in"); seen.unobserve(e.target); }
  }, { rootMargin: "0px 0px -18% 0px" });
  document.querySelectorAll("h2").forEach((h) => seen.observe(h));

  // ---------- Phones ----------
  // The class is set in <head>; here the button gets its work: the phone's own share sheet, or
  // the address on the clipboard, or at least the address to copy by hand.
  const LINK = "https://trflow.dev/";
  for (const button of document.querySelectorAll("[data-send]")) {
    button.addEventListener("click", async () => {
      const note = document.getElementById(button.dataset.send);
      if (navigator.share) {
        try {
          await navigator.share({ title: "TR Flow", text: "Windows için Türkçe otomatik tamamlama", url: LINK });
          return;
        } catch (err) {
          if (err.name === "AbortError") return;
        }
      }
      try {
        await navigator.clipboard.writeText(LINK);
        note.textContent = "Bağlantı kopyalandı. Kendine mesaj ya da e-posta olarak yapıştır.";
      } catch {
        note.textContent = "Bilgisayarında bu adresi aç: trflow.dev";
      }
    });
  }
}
