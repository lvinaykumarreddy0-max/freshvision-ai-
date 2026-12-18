"""Main Flask application for FreshVision AI."""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from flask import (
    Flask,
    flash,
    g,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)

from config import Config
from models.efficientnet_model import FreshVisionModelManager
from utils.gradcam import (
    build_gradcam_explanation,
    compute_gradcam_heatmap,
    save_gradcam_visualizations,
)
from utils.prediction import parse_class_label, run_food_inspection
from utils.preprocessing import preprocess_image_for_model, validate_and_save_image
from utils.reports import generate_csv_report, generate_pdf_report


def create_app() -> Flask:
    """Create and configure the FreshVision AI Flask application."""
    app = Flask(__name__)
    app.config.from_object(Config)

    # Ensure required runtime directories exist
    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
    os.makedirs(app.config["HEATMAP_FOLDER"], exist_ok=True)
    os.makedirs(app.config["IMAGE_ASSETS_FOLDER"], exist_ok=True)
    os.makedirs(os.path.dirname(app.config["MODEL_PATH"]), exist_ok=True)

    # Initialize database and AI model manager
    with app.app_context():
        init_db(app.config["DATABASE_PATH"])

    model_manager = FreshVisionModelManager(
        model_path=app.config["MODEL_PATH"],
        class_names=app.config["CLASS_NAMES"],
    )
    app.extensions["model_manager"] = model_manager

    def get_db() -> sqlite3.Connection:
        if "db" not in g:
            conn = sqlite3.connect(app.config["DATABASE_PATH"])
            conn.row_factory = sqlite3.Row
            g.db = conn
        return g.db

    @app.teardown_appcontext
    def close_db(exception: Optional[BaseException] = None) -> None:
        db = g.pop("db", None)
        if db is not None:
            db.close()

    @app.context_processor
    def inject_global_context() -> Dict[str, Any]:
        manager: FreshVisionModelManager = app.extensions["model_manager"]
        return {
            "model_status": manager.get_status(),
            "configured_classes": get_display_classes(app.config["CLASS_NAMES"]),
            "current_year": datetime.now().year,
        }

    # ------------------------------------------------------------------
    # Dashboard Route
    # ------------------------------------------------------------------
    @app.route("/")
    def dashboard():
        db = get_db()
        summary = fetch_summary_stats(db)
        recent_records = fetch_inspections(db, limit=6)
        category_breakdown = fetch_category_breakdown(db)
        daily_trend = fetch_daily_trend(db, days=7)

        return render_template(
            "dashboard.html",
            active_page="dashboard",
            summary=summary,
            recent_records=recent_records,
            category_breakdown=category_breakdown,
            daily_trend=daily_trend,
        )

    # ------------------------------------------------------------------
    # Upload & Prediction Routes
    # ------------------------------------------------------------------
    @app.route("/upload", methods=["GET"])
    def upload_page():
        return render_template("upload.html", active_page="upload")

    @app.route("/predict", methods=["POST"])
    @app.route("/upload", methods=["POST"])
    def predict():
        uploaded_file = request.files.get("image")
        try:
            saved_meta = validate_and_save_image(
                file_storage=uploaded_file,
                upload_folder=app.config["UPLOAD_FOLDER"],
                allowed_extensions=app.config["ALLOWED_EXTENSIONS"],
            )
        except ValueError as err:
            flash(str(err), "danger")
            return redirect(url_for("upload_page"))
        except Exception as exc:
            flash(f"Unexpected error while processing uploaded image: {exc}", "danger")
            return redirect(url_for("upload_page"))

        manager: FreshVisionModelManager = app.extensions["model_manager"]
        try:
            result = run_food_inspection(
                image_path=saved_meta["saved_path"],
                model_manager=manager,
                heatmap_folder=app.config["HEATMAP_FOLDER"],
                target_size=app.config["IMAGE_SIZE"],
            )
        except Exception as exc:
            flash(f"Inspection failed during model execution: {exc}", "danger")
            return redirect(url_for("upload_page"))

        if not result.get("model_loaded"):
            session["pending_unloaded_inspection"] = {
                "image_name": saved_meta["original_name"],
                "image_path": saved_meta["relative_path"],
                "width": saved_meta["width"],
                "height": saved_meta["height"],
                "format": saved_meta["format"],
                "file_size_kb": saved_meta["file_size_kb"],
                "status_message": result["status_message"],
                "explanation": result["explanation"],
                "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }
            flash(
                "Image uploaded successfully, but trained EfficientNet-B0 weights are not loaded. "
                "No fake predictions were generated.",
                "warning",
            )
            return redirect(url_for("results_model_unavailable"))

        db = get_db()
        created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cursor = db.execute(
            """
            INSERT INTO inspections (
                image_name, image_path, heatmap_path, comparison_path,
                food_category, freshness_status, confidence,
                top_predictions_json, explanation, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                saved_meta["original_name"],
                saved_meta["relative_path"],
                result["heatmap_relative_path"],
                result["comparison_relative_path"],
                result["food_category"],
                result["freshness_status"],
                result["confidence"],
                json.dumps(result["top_predictions"]),
                result["explanation"],
                created_at,
            ),
        )
        db.commit()
        new_id = cursor.lastrowid
        flash("Food quality inspection completed successfully.", "success")
        return redirect(url_for("results", inspection_id=new_id))

    # ------------------------------------------------------------------
    # Results & Grad-CAM Routes
    # ------------------------------------------------------------------
    @app.route("/results/model-unavailable")
    def results_model_unavailable():
        pending = session.get("pending_unloaded_inspection")
        if not pending:
            flash("Upload an image to inspect produce freshness.", "info")
            return redirect(url_for("upload_page"))

        return render_template(
            "results.html",
            active_page="upload",
            record=pending,
            top_predictions=[],
            model_unavailable_mode=True,
        )

    @app.route("/results/<int:inspection_id>")
    def results(inspection_id: int):
        db = get_db()
        record = fetch_inspection_by_id(db, inspection_id)
        if record is None:
            flash("Inspection record not found.", "warning")
            return redirect(url_for("history"))

        top_predictions: List[Dict[str, Any]] = []
        raw_json = record.get("top_predictions_json")
        if raw_json:
            try:
                top_predictions = json.loads(raw_json)
            except ValueError:
                top_predictions = []

        return render_template(
            "results.html",
            active_page="history",
            record=record,
            top_predictions=top_predictions,
            model_unavailable_mode=False,
        )

    @app.route("/gradcam/<int:inspection_id>", methods=["GET", "POST"])
    def gradcam_endpoint(inspection_id: int):
        """Return or regenerate Grad-CAM visualization for a stored inspection."""
        db = get_db()
        record = fetch_inspection_by_id(db, inspection_id)
        if record is None:
            return jsonify({"error": "Inspection record not found."}), 404

        static_root = os.path.join(app.root_path, "static")
        heatmap_rel = record.get("heatmap_path")
        comparison_rel = record.get("comparison_path")

        if (
            heatmap_rel
            and os.path.isfile(os.path.join(static_root, heatmap_rel))
            and request.method == "GET"
        ):
            return jsonify(
                {
                    "id": inspection_id,
                    "heatmap_url": url_for("static", filename=heatmap_rel),
                    "comparison_url": url_for("static", filename=comparison_rel) if comparison_rel else None,
                    "explanation": record.get("explanation"),
                }
            )

        manager: FreshVisionModelManager = app.extensions["model_manager"]
        if not manager.is_loaded or manager.model is None:
            return jsonify({"error": manager.status_message}), 503

        orig_abs = os.path.join(static_root, record["image_path"])
        if not os.path.isfile(orig_abs):
            return jsonify({"error": "Original uploaded image file is missing."}), 404

        img_tensor, _ = preprocess_image_for_model(orig_abs, target_size=app.config["IMAGE_SIZE"])
        heatmap = compute_gradcam_heatmap(manager.model, img_tensor)
        base_stem = os.path.splitext(os.path.basename(orig_abs))[0]
        vis_paths = save_gradcam_visualizations(
            original_image_path=orig_abs,
            heatmap=heatmap,
            heatmap_folder=app.config["HEATMAP_FOLDER"],
            base_stem=base_stem,
            food_category=record["food_category"],
            freshness_status=record["freshness_status"],
            confidence=float(record["confidence"]),
        )
        explanation = build_gradcam_explanation(
            food_category=record["food_category"],
            freshness_status=record["freshness_status"],
            confidence=float(record["confidence"]),
            heatmap=heatmap,
        )

        db.execute(
            """
            UPDATE inspections
            SET heatmap_path = ?, comparison_path = ?, explanation = ?
            WHERE id = ?
            """,
            (
                vis_paths["heatmap_relative_path"],
                vis_paths["comparison_relative_path"],
                explanation,
                inspection_id,
            ),
        )
        db.commit()

        return jsonify(
            {
                "id": inspection_id,
                "heatmap_url": url_for("static", filename=vis_paths["heatmap_relative_path"]),
                "comparison_url": url_for("static", filename=vis_paths["comparison_relative_path"]),
                "explanation": explanation,
            }
        )

    # ------------------------------------------------------------------
    # History & Delete Routes
    # ------------------------------------------------------------------
    @app.route("/history")
    def history():
        db = get_db()
        search_query = request.args.get("q", "").strip()
        status_filter = request.args.get("status", "").strip()
        category_filter = request.args.get("category", "").strip()
        sort_by = request.args.get("sort", "newest").strip()

        records = fetch_inspections(
            db,
            search_query=search_query,
            status_filter=status_filter,
            category_filter=category_filter,
            sort_by=sort_by,
        )
        categories = fetch_distinct_categories(db)
        summary = compute_summary_from_records(records)

        return render_template(
            "history.html",
            active_page="history",
            records=records,
            categories=categories,
            summary=summary,
            filters={
                "q": search_query,
                "status": status_filter,
                "category": category_filter,
                "sort": sort_by,
            },
        )

    @app.route("/history/delete/<int:inspection_id>", methods=["POST"])
    def delete_inspection(inspection_id: int):
        db = get_db()
        record = fetch_inspection_by_id(db, inspection_id)
        if record is None:
            flash("Inspection record was not found or already deleted.", "warning")
            return redirect(url_for("history"))

        db.execute("DELETE FROM inspections WHERE id = ?", (inspection_id,))
        db.commit()

        static_root = os.path.join(app.root_path, "static")
        for rel_key in ("image_path", "heatmap_path", "comparison_path"):
            rel_val = record.get(rel_key)
            if rel_val:
                abs_path = os.path.join(static_root, rel_val)
                if os.path.isfile(abs_path):
                    try:
                        os.remove(abs_path)
                    except OSError:
                        pass

        flash(f"Deleted inspection record #{inspection_id} ({record['image_name']}).", "success")
        return redirect(url_for("history"))

    # ------------------------------------------------------------------
    # Report Download Routes (PDF & CSV)
    # ------------------------------------------------------------------
    @app.route("/download/csv")
    @app.route("/download/csv/<int:inspection_id>")
    def download_csv(inspection_id: Optional[int] = None):
        db = get_db()
        if inspection_id is not None:
            record = fetch_inspection_by_id(db, inspection_id)
            if record is None:
                flash("Inspection record not found for CSV export.", "warning")
                return redirect(url_for("history"))
            records = [record]
            summary = compute_summary_from_records(records)
            filename = f"freshvision_inspection_{inspection_id}.csv"
        else:
            search_query = request.args.get("q", "").strip()
            status_filter = request.args.get("status", "").strip()
            category_filter = request.args.get("category", "").strip()
            records = fetch_inspections(
                db,
                search_query=search_query,
                status_filter=status_filter,
                category_filter=category_filter,
            )
            summary = compute_summary_from_records(records)
            filename = f"freshvision_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"

        csv_stream = generate_csv_report(records=records, summary=summary)
        return send_file(
            csv_stream,
            mimetype="text/csv; charset=utf-8",
            as_attachment=True,
            download_name=filename,
        )

    @app.route("/download/pdf")
    @app.route("/download/pdf/<int:inspection_id>")
    def download_pdf(inspection_id: Optional[int] = None):
        db = get_db()
        static_root = os.path.join(app.root_path, "static")

        if inspection_id is not None:
            record = fetch_inspection_by_id(db, inspection_id)
            if record is None:
                flash("Inspection record not found for PDF export.", "warning")
                return redirect(url_for("history"))
            records = [record]
            summary = compute_summary_from_records(records)
            single_record = record
            filename = f"freshvision_inspection_{inspection_id}.pdf"
        else:
            search_query = request.args.get("q", "").strip()
            status_filter = request.args.get("status", "").strip()
            category_filter = request.args.get("category", "").strip()
            records = fetch_inspections(
                db,
                search_query=search_query,
                status_filter=status_filter,
                category_filter=category_filter,
            )
            summary = compute_summary_from_records(records)
            single_record = None
            filename = f"freshvision_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"

        pdf_stream = generate_pdf_report(
            records=records,
            summary=summary,
            static_root=static_root,
            single_record=single_record,
        )
        return send_file(
            pdf_stream,
            mimetype="application/pdf",
            as_attachment=True,
            download_name=filename,
        )

    # ------------------------------------------------------------------
    # About & Stats API Routes
    # ------------------------------------------------------------------
    @app.route("/about")
    def about():
        return render_template("about.html", active_page="about")

    @app.route("/api/stats")
    def api_stats():
        db = get_db()
        return jsonify(
            {
                "summary": fetch_summary_stats(db),
                "category_breakdown": fetch_category_breakdown(db),
                "model_status": app.extensions["model_manager"].get_status(),
            }
        )

    # ------------------------------------------------------------------
    # Error Handlers
    # ------------------------------------------------------------------
    @app.errorhandler(413)
    def request_entity_too_large(_error):
        flash("File is too large. Maximum allowed upload size is 10 MB.", "danger")
        return redirect(url_for("upload_page"))

    @app.errorhandler(404)
    def page_not_found(_error):
        return (
            render_template(
                "about.html",
                active_page="",
                error_banner="The requested page was not found (404). Showing FreshVision AI overview instead.",
            ),
            404,
        )

    @app.errorhandler(500)
    def internal_server_error(_error):
        flash("An internal server error occurred. Please try again.", "danger")
        return redirect(url_for("dashboard"))

    return app


# ----------------------------------------------------------------------
# SQLite Schema & Query Helpers
# ----------------------------------------------------------------------
def init_db(db_path: str) -> None:
    """Create the SQLite inspections table if it does not already exist."""
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS inspections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                image_name TEXT NOT NULL,
                image_path TEXT NOT NULL,
                heatmap_path TEXT,
                comparison_path TEXT,
                food_category TEXT NOT NULL,
                freshness_status TEXT NOT NULL,
                confidence REAL NOT NULL,
                top_predictions_json TEXT,
                explanation TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()
    finally:
        conn.close()


def fetch_summary_stats(db: sqlite3.Connection) -> Dict[str, Any]:
    row = db.execute(
        """
        SELECT
            COUNT(*) AS total_inspections,
            COALESCE(SUM(CASE WHEN freshness_status = 'Fresh' THEN 1 ELSE 0 END), 0) AS fresh_count,
            COALESCE(SUM(CASE WHEN freshness_status = 'Rotten' THEN 1 ELSE 0 END), 0) AS rotten_count,
            COALESCE(AVG(confidence), 0.0) AS avg_confidence
        FROM inspections
        """
    ).fetchone()

    total = int(row["total_inspections"]) if row else 0
    fresh = int(row["fresh_count"]) if row else 0
    rotten = int(row["rotten_count"]) if row else 0
    avg_conf = round(float(row["avg_confidence"]), 2) if row else 0.0
    fresh_rate = round((fresh / total) * 100.0, 1) if total > 0 else 0.0

    return {
        "total_inspections": total,
        "fresh_count": fresh,
        "rotten_count": rotten,
        "fresh_rate": fresh_rate,
        "avg_confidence": avg_conf,
    }


def compute_summary_from_records(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(records)
    fresh = sum(1 for r in records if r.get("freshness_status") == "Fresh")
    rotten = sum(1 for r in records if r.get("freshness_status") == "Rotten")
    avg_conf = round(sum(float(r.get("confidence", 0.0)) for r in records) / total, 2) if total > 0 else 0.0
    fresh_rate = round((fresh / total) * 100.0, 1) if total > 0 else 0.0
    return {
        "total_inspections": total,
        "fresh_count": fresh,
        "rotten_count": rotten,
        "fresh_rate": fresh_rate,
        "avg_confidence": avg_conf,
    }


def fetch_inspections(
    db: sqlite3.Connection,
    search_query: str = "",
    status_filter: str = "",
    category_filter: str = "",
    sort_by: str = "newest",
    limit: Optional[int] = None,
) -> List[Dict[str, Any]]:
    query = "SELECT * FROM inspections WHERE 1=1"
    params: List[Any] = []

    if search_query:
        query += " AND (LOWER(image_name) LIKE ? OR LOWER(food_category) LIKE ?)"
        like_term = f"%{search_query.lower()}%"
        params.extend([like_term, like_term])

    if status_filter in {"Fresh", "Rotten"}:
        query += " AND freshness_status = ?"
        params.append(status_filter)

    if category_filter:
        query += " AND food_category = ?"
        params.append(category_filter)

    order_map = {
        "newest": "created_at DESC, id DESC",
        "oldest": "created_at ASC, id ASC",
        "confidence_desc": "confidence DESC, id DESC",
        "confidence_asc": "confidence ASC, id DESC",
    }
    query += f" ORDER BY {order_map.get(sort_by, 'created_at DESC, id DESC')}"

    if limit is not None:
        query += " LIMIT ?"
        params.append(limit)

    rows = db.execute(query, params).fetchall()
    return [dict(row) for row in rows]


def fetch_inspection_by_id(db: sqlite3.Connection, inspection_id: int) -> Optional[Dict[str, Any]]:
    row = db.execute("SELECT * FROM inspections WHERE id = ?", (inspection_id,)).fetchone()
    return dict(row) if row else None


def fetch_distinct_categories(db: sqlite3.Connection) -> List[str]:
    rows = db.execute("SELECT DISTINCT food_category FROM inspections ORDER BY food_category ASC").fetchall()
    return [row["food_category"] for row in rows]


def fetch_category_breakdown(db: sqlite3.Connection) -> List[Dict[str, Any]]:
    rows = db.execute(
        """
        SELECT
            food_category,
            SUM(CASE WHEN freshness_status = 'Fresh' THEN 1 ELSE 0 END) AS fresh_count,
            SUM(CASE WHEN freshness_status = 'Rotten' THEN 1 ELSE 0 END) AS rotten_count,
            COUNT(*) AS total_count
        FROM inspections
        GROUP BY food_category
        ORDER BY total_count DESC, food_category ASC
        LIMIT 10
        """
    ).fetchall()
    return [dict(row) for row in rows]


def fetch_daily_trend(db: sqlite3.Connection, days: int = 7) -> List[Dict[str, Any]]:
    rows = db.execute(
        """
        SELECT
            SUBSTR(created_at, 1, 10) AS inspect_date,
            SUM(CASE WHEN freshness_status = 'Fresh' THEN 1 ELSE 0 END) AS fresh_count,
            SUM(CASE WHEN freshness_status = 'Rotten' THEN 1 ELSE 0 END) AS rotten_count
        FROM inspections
        GROUP BY SUBSTR(created_at, 1, 10)
        ORDER BY inspect_date DESC
        LIMIT ?
        """,
        (days,),
    ).fetchall()
    return list(reversed([dict(row) for row in rows]))


def get_display_classes(class_names: List[str]) -> List[Dict[str, str]]:
    """Return structured 20-class metadata for display on Upload and About pages."""
    items: List[Dict[str, str]] = []
    for raw in class_names:
        freshness, food = parse_class_label(raw)
        items.append({"raw": raw, "freshness": freshness, "food": food})
    return items


app = create_app()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
