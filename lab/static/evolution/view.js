"use strict";

(() => {
  const library = document.getElementById("evo-library");
  const fileInput = document.getElementById("evo-file");
  const canvas = document.getElementById("evo-canvas");
  const play = document.getElementById("evo-play");
  const reset = document.getElementById("evo-reset");
  const status = document.getElementById("evo-status");
  let samples, painting, selected = "", frame = null, loadId = 0, loading = false;

  function render() {
    painting.draw(canvas);
    document.getElementById("evo-generation").textContent = painting.generation.toLocaleString("pl-PL");
    document.getElementById("evo-count").textContent = painting.layers.length + Number(!!painting.candidate);
    document.getElementById("evo-error").textContent = painting.rmse.toLocaleString("pl-PL", {maximumFractionDigits: 2});
  }

  function controls() {
    play.disabled = loading || !painting || painting.finished;
    reset.disabled = loading || !painting;
    play.textContent = frame !== null ? "Pauza" : painting?.generation ? "Wznów" : "Uruchom";
    if (painting?.finished) play.textContent = "Zakończono";
  }

  function pause() {
    if (frame === null) return;
    cancelAnimationFrame(frame);
    frame = null;
    controls();
    status.textContent = "Wstrzymano ewolucję.";
  }

  function tick() {
    // Bound the work per frame so pause and navigation stay responsive.
    const deadline = performance.now() + 6;
    for (let i = 0; i < 32 && !painting.finished && performance.now() < deadline; i++) painting.step();
    render();
    frame = painting.finished ? null : requestAnimationFrame(tick);
    if (painting.finished) {
      controls();
      status.textContent = "Przebieg zakończony. Możesz ponownie wylosować układ początkowy.";
    }
  }

  function restart() {
    pause();
    painting = new EvolutionPainting(samples);
    render();
    controls();
    status.textContent = "Układ początkowy gotowy. Uruchom ewolucję.";
  }

  async function loadPhoto(url, name, preset, local = false) {
    const ticket = ++loadId;
    pause();
    loading = true;
    controls();
    status.textContent = "Wczytywanie zdjęcia…";
    try {
      const photo = new Image();
      photo.src = url;
      await photo.decode();
      if (ticket !== loadId) return;
      const longest = Math.max(photo.naturalWidth, photo.naturalHeight);
      const grid = document.createElement("canvas");
      grid.width = Math.max(1, Math.round(photo.naturalWidth / longest * 128));
      grid.height = Math.max(1, Math.round(photo.naturalHeight / longest * 128));
      const ctx = grid.getContext("2d");
      ctx.fillStyle = "#fff";
      ctx.fillRect(0, 0, grid.width, grid.height);
      ctx.drawImage(photo, 0, 0, grid.width, grid.height);
      samples = ctx.getImageData(0, 0, grid.width, grid.height);
      photo.id = "evo-photo";
      photo.alt = name;
      document.getElementById(photo.id).replaceWith(photo);
      document.getElementById("evo-name").textContent = name;
      selected = preset;
      library.value = preset;
      canvas.width = Math.max(1, Math.round(960 * photo.naturalWidth / longest));
      canvas.height = Math.max(1, Math.round(960 * photo.naturalHeight / longest));
      canvas.hidden = false;
      restart();
    } catch {
      if (ticket !== loadId) return;
      library.value = selected;
      status.textContent = "Nie udało się odczytać obrazu. Wybierz inne zdjęcie JPG, PNG lub WebP.";
    } finally {
      if (local) URL.revokeObjectURL(url);
      if (ticket === loadId) {
        loading = false;
        controls();
      }
    }
  }

  library.options[0].disabled = true;
  library.addEventListener("change", () => {
    loadPhoto(library.value, library.selectedOptions[0].textContent, library.value);
  });
  document.getElementById("evo-upload").addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", () => {
    const file = fileInput.files[0];
    fileInput.value = "";
    if (file) loadPhoto(URL.createObjectURL(file), file.name, "", true);
  });
  reset.addEventListener("click", restart);
  play.addEventListener("click", () => {
    if (frame !== null) return pause();
    frame = requestAnimationFrame(tick);
    controls();
    status.textContent = "Ewolucja w toku.";
  });

  function onRoute() {
    if (location.hash !== "#evolution") return pause();
    if (!painting && !loading && library.options.length > 1) {
      const first = library.options[1];
      library.value = first.value;
      loadPhoto(first.value, first.textContent, first.value);
    }
  }
  window.addEventListener("hashchange", onRoute);
  document.addEventListener("visibilitychange", () => { if (document.hidden) pause(); });
  onRoute();
})();
