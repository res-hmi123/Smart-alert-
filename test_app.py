#!/usr/bin/env python3
# Simple test to check if Flask can start without ML dependencies

# Fix TensorFlow temporary directory issue
import os
os.environ['TMPDIR'] = os.path.join(os.getcwd(), 'tmp')
os.makedirs(os.environ['TMPDIR'], exist_ok=True)

from flask import Flask, render_template, request, jsonify, session, redirect, url_for, flash
from flask_socketio import SocketIO, emit
import json
import sqlite3
from datetime import datetime
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
from functools import wraps

app = Flask(__name__)
app.config['SECRET_KEY'] = 'safety-squad-hackathon-2024'
socketio = SocketIO(app, cors_allowed_origins="*")

@app.route('/')
def index():
    return "Safety Squad App is running!"

@app.route('/test')
def test():
    return jsonify({"status": "success", "message": "App is working!"})

if __name__ == '__main__':
    print("Starting Safety Squad app...")
    print(f"Temporary directory set to: {os.environ.get('TMPDIR')}")
    socketio.run(app, debug=True, host='0.0.0.0', port=4000)
