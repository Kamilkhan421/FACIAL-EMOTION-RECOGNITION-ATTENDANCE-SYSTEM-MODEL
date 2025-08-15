#!/usr/bin/env python3
"""
Startup script for the Real-Time Chat Application
"""

import os
import sys
from app import app, socketio, db

def create_default_room():
    """Create a default chat room if none exist"""
    from app import ChatRoom, User
    
    # Check if any rooms exist
    if ChatRoom.query.first() is None:
        # Get the first user (or create one if none exist)
        user = User.query.first()
        if user is None:
            print("No users found. Please register first.")
            return
        
        # Create default rooms
        default_rooms = [
            {
                'name': 'General',
                'description': 'General discussion room for everyone'
            },
            {
                'name': 'Random',
                'description': 'Random topics and casual conversation'
            },
            {
                'name': 'Help & Support',
                'description': 'Get help and support from the community'
            }
        ]
        
        for room_data in default_rooms:
            room = ChatRoom(
                name=room_data['name'],
                description=room_data['description'],
                created_by=user.id
            )
            db.session.add(room)
        
        db.session.commit()
        print("Default chat rooms created successfully!")

def main():
    """Main startup function"""
    print("🚀 Starting Real-Time Chat Application...")
    
    # Set environment
    env = os.environ.get('FLASK_ENV', 'development')
    print(f"Environment: {env}")
    
    # Create database tables
    with app.app_context():
        db.create_all()
        print("✅ Database initialized")
        
        # Create default rooms
        create_default_room()
    
    # Get configuration
    host = os.environ.get('HOST', '0.0.0.0')
    port = int(os.environ.get('PORT', 5000))
    debug = env == 'development'
    
    print(f"🌐 Server will run on http://{host}:{port}")
    print(f"🔧 Debug mode: {debug}")
    print("📱 Open your browser and navigate to the URL above")
    print("⏹️  Press Ctrl+C to stop the server")
    print("-" * 50)
    
    try:
        # Start the application
        socketio.run(
            app,
            host=host,
            port=port,
            debug=debug,
            use_reloader=debug
        )
    except KeyboardInterrupt:
        print("\n🛑 Server stopped by user")
    except Exception as e:
        print(f"❌ Error starting server: {e}")
        sys.exit(1)

if __name__ == '__main__':
    main()
