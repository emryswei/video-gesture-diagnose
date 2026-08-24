from pathlib import Path


INDEX_HTML = Path(__file__).parents[1] / "static" / "index.html"


def test_completed_analysis_keeps_total_time_visible():
    html = INDEX_HTML.read_text(encoding="utf-8")
    success_handler = html.split("payload.status === 'succeeded'", 1)[1].split(
        "await new Promise(resolve => setTimeout(resolve, 1500));", 1
    )[0]

    assert "stopAnalysisTimer();" in success_handler
    assert "showProgress(100" in success_handler
    assert "progress.hidden = true;" not in success_handler
    assert "Total analysis time<strong id=\"analysis-time-metric\"" in html
    assert "formatCompletedElapsed(analysisElapsedMs)" in html


def test_subsecond_cached_analysis_has_a_readable_duration():
    html = INDEX_HTML.read_text(encoding="utf-8")

    assert "milliseconds < 1000 ? '<1 s'" in html


def test_result_can_be_reanalyzed_without_using_cache():
    html = INDEX_HTML.read_text(encoding="utf-8")

    assert 'id="reanalyze-button"' in html
    assert "body.append('force_reanalyze', String(forceReanalyze));" in html
    assert "submitAnalysis(true)" in html


def test_page_refresh_cancels_and_destroys_active_analysis():
    html = INDEX_HTML.read_text(encoding="utf-8")

    assert "let activeAnalysisId = null;" in html
    assert "activeAnalysisId = payload.analysis_id;" in html
    assert "window.addEventListener('pagehide', cancelAnalysisOnPageExit);" in html
    assert "navigator.sendBeacon" in html
    assert "/cancel`" in html


def test_video_player_includes_landmark_overlay_controls():
    html = INDEX_HTML.read_text(encoding="utf-8")

    assert 'id="landmark-overlay"' in html
    assert 'id="show-skeleton"' in html
    assert 'id="show-trails"' in html
    assert 'id="show-roi"' in html
    assert "HAND_CONNECTIONS" in html
    assert "nearestLandmarkFrame(video.currentTime)" in html
    assert "requestAnimationFrame(drawLandmarkOverlay)" in html


def test_landmark_canvas_composites_the_original_video_before_the_overlay():
    html = INDEX_HTML.read_text(encoding="utf-8")
    draw_handler = html.split("function drawLandmarkOverlay()", 1)[1].split(
        "function startOverlayAnimation()", 1
    )[0]

    assert "landmarkContext.drawImage(video" in draw_handler
    assert draw_handler.index("landmarkContext.drawImage(video") < draw_handler.index(
        "drawHandSkeleton(hand, box)"
    )
