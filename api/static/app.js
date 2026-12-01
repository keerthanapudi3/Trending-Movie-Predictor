const PRESETS = {
    spiderman: {
        title: "Spider-Man: Brand New Day",
        original_title: "Spider-Man: Brand New Day",
        release_date: "2026-07-29",
        original_language: "en",
        vote_count: 5923,
        vote_average: 8.47,
        overview:
            "Fighting crime full-time as Spider-Man in a world that doesn't remember him and the pressure of seeing his old friends move on without him sparks a change in Peter Parker he may not have the power to control.",
    },
    hailmary: {
        title: "Project Hail Mary",
        original_title: "Project Hail Mary",
        release_date: "2026-03-15",
        original_language: "en",
        vote_count: 8418,
        vote_average: 8.64,
        overview:
            "Science teacher Ryland Grace wakes up on a spaceship light years from home with no recollection of who he is or how he got there. He must solve the riddle of the mysterious substance causing the sun to die out.",
    },
    hope: {
        title: "Hope",
        original_title: "호프",
        release_date: "2026-07-15",
        original_language: "ko",
        vote_count: 295,
        vote_average: 6.86,
        overview:
            "In the remote South Korean village of Hope Harbor, police chief Bum-seok and officer Sung-ae are called to investigate a mysterious creature wreaking havoc on the community.",
    },
    upcoming: {
        title: "Interstellar 2: Beyond The Event Horizon",
        original_title: "Interstellar 2: Beyond The Event Horizon",
        release_date: "2027-07-16",
        original_language: "en",
        vote_count: 0,
        vote_average: 0.0,
        overview:
            "A new crew of astronauts and astrophysicists embark on a perilous voyage through a newly opened singularity to recover lost temporal signals.",
    },
};

document.addEventListener("DOMContentLoaded", () => {
    const tabButtons = document.querySelectorAll(".tab-btn");
    const tabPanels = document.querySelectorAll(".tab-panel");

    tabButtons.forEach((btn) => {
        btn.addEventListener("click", () => {
            tabButtons.forEach((b) => b.classList.remove("active"));
            tabPanels.forEach((p) => p.classList.remove("active"));
            btn.classList.add("active");
            document.getElementById(btn.dataset.tab).classList.add("active");
        });
    });

    const titleInput = document.getElementById("title");
    const origTitleInput = document.getElementById("original_title");
    const syncCheck = document.getElementById("sync-title");
    const voteAvgSlider = document.getElementById("vote_average");
    const voteAvgVal = document.getElementById("vote-avg-val");

    const syncOriginalTitle = () => {
        if (syncCheck.checked) {
            origTitleInput.value = titleInput.value;
            origTitleInput.readOnly = true;
        } else {
            origTitleInput.readOnly = false;
        }
    };

    syncOriginalTitle();
    titleInput.addEventListener("input", syncOriginalTitle);
    syncCheck.addEventListener("change", syncOriginalTitle);

    voteAvgSlider.addEventListener("input", () => {
        voteAvgVal.textContent = Number(voteAvgSlider.value).toFixed(2);
    });

    document.querySelectorAll(".preset-chip").forEach((chip) => {
        chip.addEventListener("click", () => {
            const preset = PRESETS[chip.dataset.preset];
            if (!preset) return;

            titleInput.value = preset.title;
            const isSame = preset.title === preset.original_title;
            syncCheck.checked = isSame;
            origTitleInput.value = preset.original_title;
            syncOriginalTitle();

            document.getElementById("release_date").value = preset.release_date;
            document.getElementById("original_language").value = preset.original_language;
            document.getElementById("vote_count").value = preset.vote_count;
            voteAvgSlider.value = preset.vote_average;
            voteAvgVal.textContent = Number(preset.vote_average).toFixed(2);
            document.getElementById("overview").value = preset.overview;

            runPrediction();
        });
    });

    const form = document.getElementById("predict-form");
    form.addEventListener("submit", (e) => {
        e.preventDefault();
        runPrediction();
    });

    async function runPrediction() {
        const submitBtn = document.getElementById("submit-btn");
        const errorEl = document.getElementById("result-error");
        const placeholderEl = document.getElementById("result-placeholder");
        const contentEl = document.getElementById("result-content");

        errorEl.classList.add("hidden");
        submitBtn.disabled = true;
        submitBtn.querySelector(".btn-text").textContent = "Predicting...";

        const payload = {
            title: titleInput.value.trim(),
            original_title: origTitleInput.value.trim() || titleInput.value.trim(),
            release_date: document.getElementById("release_date").value,
            original_language: document.getElementById("original_language").value,
            vote_count: Number(document.getElementById("vote_count").value) || 0,
            vote_average: Number(voteAvgSlider.value) || 0,
            overview: document.getElementById("overview").value.trim(),
        };

        try {
            const resp = await fetch("/api/predict", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload),
            });

            if (!resp.ok) {
                const err = await resp.json().catch(() => ({}));
                throw new Error(err.detail || `Server returned ${resp.status}`);
            }

            const data = await resp.json();

            document.getElementById("result-movie-title").textContent = data.title;
            document.getElementById("res-popularity").textContent = Number(data.predicted_popularity).toFixed(2);
            document.getElementById("res-tier").textContent = data.popularity_tier;
            document.getElementById("res-threshold").textContent = data.threshold_used;

            const badge = document.getElementById("res-hit-badge");
            badge.className = "kpi-status " + (data.is_trending_hit ? "hit" : "regular");
            badge.textContent = data.is_trending_hit ? "Trending Hit" : "Regular Movie";

            const pct = Math.max(0, Math.min(100, data.hit_probability * 100));
            document.getElementById("res-prob-text").textContent = `${pct.toFixed(1)}%`;
            document.getElementById("res-prob-bar").style.width = `${pct}%`;

            placeholderEl.classList.add("hidden");
            contentEl.classList.remove("hidden");
        } catch (err) {
            errorEl.textContent = `Prediction failed: ${err.message}`;
            errorEl.classList.remove("hidden");
        } finally {
            submitBtn.disabled = false;
            submitBtn.querySelector(".btn-text").textContent = "Run Prediction";
        }
    }
});
