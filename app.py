import os
import json
import pandas as pd
from flask import Flask, render_template, request, redirect, url_for, flash, send_file, session
from src.predict_pipeline import CropPredictor
from fpdf import FPDF
import io

app = Flask(__name__)
app.secret_key = "smart_crop_enterprise_secret_2026"
app.permanent_session_lifetime = 1800 # 30 mins

predictor = CropPredictor()

def get_metrics():
    metrics_path = "models/metrics.json"
    if os.path.exists(metrics_path):
        with open(metrics_path, "r") as f:
            return json.load(f)
    return {}

@app.route("/")
def index():
    """Landing page with project intro and action buttons."""
    return render_template("index.html")

@app.route("/dashboard")
def dashboard():
    """Consolidated dashboard for single and batch predictions."""
    history = session.get('history', [])
    
    if not history:
        flash("Please submit data or upload a CSV to view the dashboard.", "info")
        return redirect(url_for("index"))

    metrics = get_metrics()
    is_batch = session.get('last_action_was_batch', False)
    batch_count = session.get('last_batch_count', 0)
    
    summary = {
        "total_records": len(history),
        "avg_yield": round(pd.Series([e['yield'] for e in history]).mean(), 2),
        "health_rate": round(pd.Series([1 if e['health'] == "Healthy" else 0 for e in history]).mean() * 100, 1),
        "suitability_dist": pd.Series([e['suitability'] for e in history]).value_counts().to_dict(),
        "cluster_dist": pd.Series([e['cluster'] for e in history]).value_counts().to_dict(),
        "yield_labels": [f"P{i+1}" for i in range(len(history))],
        "yield_values": [e['yield'] for e in history],
        "cluster_points": {c: [{'x': float(e['raw_input']['rainfall']), 'y': float(e['yield'])} for e in history if e['cluster'] == c] for c in pd.Series([e['cluster'] for e in history]).unique()},
        "scatter_data": [{'x': float(e['raw_input']['fertilizer']), 'y': float(e['yield'])} for e in history],
        "last_batch_count": batch_count,
        "latest_health": history[-1]['health'],
        "latest_health_prob": history[-1]['health_prob'],
        "latest_suitability": history[-1]['suitability']
    }

    recent_entries = history[::-1][:20]  # Show last 20 in table
    heatmap_labels = ["High", "Medium", "Low"]
    
    return render_template("dashboard.html", 
                           metrics=metrics, 
                           summary=summary,
                           recent_entries=recent_entries,
                           is_batch=is_batch,
                           heatmap_labels=heatmap_labels)

@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "POST":
        try:
            data = {
                "soil": request.form["soil"],
                "rainfall": float(request.form["rainfall"]),
                "temperature": float(request.form["temperature"]),
                "humidity": float(request.form["humidity"]),
                "fertilizer": float(request.form["fertilizer"]),
                "season": request.form["season"],
                # Defaults for simplified inputs
                "pesticide": "Low",
                "irrigation": 10.0,
                "previous_yield": 2.0,
                "field_area": 1.0,
                "crop_type": "General",
                "experience": 5,
                "soil_ph": 6.5,
                "organic_matter": 1.5
            }
            prediction = predictor.predict(data)
            
            history = session.get('history', [])
            history.append(prediction)
            session['history'] = history[-100:]  # Limit to 100
            session['last_action_was_batch'] = False
            
            flash("AI Analysis Complete! Detailed results are available in your dashboard.", "success")
            return redirect(url_for("dashboard"))
        except Exception as e:
            flash(f"Manual Prediction Error: {str(e)}", "danger")
            return redirect(url_for("predict"))

    return render_template("predict.html")

@app.route("/upload", methods=["GET", "POST"])
def upload():
    if request.method == "POST":
        file = request.files.get("file")
        if not file or not file.filename.endswith(".csv"):
            flash("Please upload a valid CSV file.", "warning")
            return redirect(url_for("upload"))
            
        try:
            df = pd.read_csv(file)
            
            # Professional Validation
            required = ["Soil_Type", "Rainfall_mm", "Temperature_C", "Humidity_percent", 
                        "Fertilizer_kg", "Pesticide_Usage", "Irrigation_Hours", 
                        "Previous_Yield", "Season"]
            missing = [c for c in required if c not in df.columns]
            if missing:
                flash(f"CSV missing mandatory columns: {', '.join(missing)}", "danger")
                return redirect(url_for("upload"))

            results = []
            for _, row in df.iterrows():
                try:
                    data = {
                        "soil": str(row["Soil_Type"]),
                        "rainfall": float(row["Rainfall_mm"]),
                        "temperature": float(row["Temperature_C"]),
                        "humidity": float(row["Humidity_percent"]),
                        "fertilizer": float(row["Fertilizer_kg"]),
                        "pesticide": str(row["Pesticide_Usage"]),
                        "irrigation": float(row["Irrigation_Hours"]),
                        "previous_yield": float(row["Previous_Yield"]),
                        "season": str(row["Season"])
                    }
                    results.append(predictor.predict(data))
                except Exception:
                    continue # Skip malformed rows
            
            if not results:
                flash("No valid data found in CSV.", "danger")
                return redirect(url_for("upload"))

            # Calculate Batch Summary
            res_df = pd.DataFrame(results)
            session['prediction_results'] = {
                'is_batch': True,
                'summary': {
                    'total': len(results),
                    'avg_yield': round(res_df["yield"].mean(), 2),
                    'healthy_pct': round((res_df["health"] == "Healthy").mean() * 100, 2),
                    'suitability_dist': res_df["suitability"].value_counts().to_dict(),
                    'cluster_dist': res_df["cluster"].value_counts().to_dict()
                },
                'entries': results[::-1][:20] # Last 20 results
            }
            
            if not results:
                flash("No valid data points found in CSV.", "error")
                return redirect(url_for("upload"))

            history = session.get('history', [])
            history.extend(results)
            session['history'] = history[-100:]
            session['last_action_was_batch'] = True
            session['last_batch_count'] = len(results)
            
            flash(f"Batch Processing Complete: {len(results)} records analyzed and added to history.", "success")
            return redirect(url_for("dashboard"))
            
        except Exception as e:
            flash(f"System Error during Upload: {str(e)}", "danger")
            return redirect(url_for("upload"))
            
    return render_template("upload.html")

@app.route("/report")
def download_report():
    history = session.get('history', [])
    if not history:
        return "No data available in current session."
    
    is_batch = session.get('last_action_was_batch', False)
    
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", 'B', 16)
    pdf.cell(0, 10, "Smart Crop AI - Intelligence Report", 0, 1, 'C')
    pdf.ln(10)
    
    pdf.set_font("Arial", '', 12)
    if is_batch:
        batch_count = session.get('last_batch_count', 0)
        recent_batch = history[-batch_count:]
        avg_yield = round(sum(e['yield'] for e in recent_batch) / len(recent_batch), 2)
        
        pdf.cell(0, 10, f"Analysis Type: Batch Upload", 0, 1)
        pdf.cell(0, 10, f"Total Records in Batch: {batch_count}", 0, 1)
        pdf.cell(0, 10, f"Average Yield (Batch): {avg_yield} tons/ha", 0, 1)
    else:
        latest = history[-1]
        pdf.cell(0, 10, f"Analysis Type: Manual Entry", 0, 1)
        pdf.cell(0, 10, f"Predicted Yield: {latest['yield']} tons/ha", 0, 1)
        pdf.cell(0, 10, f"Crop Health: {latest['health']}", 0, 1)
        pdf.cell(0, 10, f"Suitability Class: {latest['suitability']}", 0, 1)
        
    output = io.BytesIO()
    pdf_str = pdf.output(dest='S')
    output.write(pdf_str)
    output.seek(0)
    return send_file(output, as_attachment=True, download_name="smartcrop_report.pdf", mimetype="application/pdf")

if __name__ == "__main__":
    app.run(debug=True)
