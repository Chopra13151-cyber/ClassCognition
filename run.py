""" 
Class Cognition — Quick Start
Run this file to start the server: python run.py
Then open: http://localhost:5050
"""
from app import app, init_db, train_model, load_recognizer 



# python run.py in terminal         Open http://localhost:5050 in browser


if __name__ == "__main__":
    init_db()
    rec, lm = load_recognizer()
    print("\n" + "─"*54)
    print("  🎓  CLASS COGNITION — AI Attendance System")
    print("─"*54)
    print(f"  ✅  Database        : Ready")
    print(f"  {'✅' if rec else '⚠️ '}  AI Model         : {'Loaded ('+str(len(lm))+' students)' if rec else 'Not trained yet — register students first'}")
    print(f"  🌐  Server URL      : http://localhost:5050")
    print("─"*54 + "\n")
    app.run(debug=False, host="0.0.0.0", port=5050)