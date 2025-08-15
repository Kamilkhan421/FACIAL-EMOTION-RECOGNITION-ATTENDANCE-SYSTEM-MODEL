# Real-Time Chat Application

A modern, real-time chat application built with Python Flask, WebSocket technology, and a beautiful responsive frontend. This application enables instant messaging with secure authentication, group chats, and live notifications.

## Features

- **Real-Time Messaging**: Instant message delivery using WebSocket technology
- **User Authentication**: Secure user registration and login system
- **Chat Rooms**: Create and join multiple chat rooms
- **Live Notifications**: Real-time updates for new messages and user activity
- **Responsive Design**: Modern, mobile-friendly interface
- **User Status**: See who's online and when users were last active
- **Typing Indicators**: Know when someone is typing
- **Message History**: Persistent message storage in SQLite database

## Technology Stack

- **Backend**: Python Flask with Flask-SocketIO
- **Database**: SQLite with SQLAlchemy ORM
- **Real-Time**: WebSocket communication via Socket.IO
- **Frontend**: HTML5, CSS3, JavaScript (Vanilla)
- **Authentication**: Flask-Login with password hashing
- **Styling**: Modern CSS with glassmorphism effects

## Performance Specifications

- **Concurrent Users**: Supports up to 1,000 simultaneous users
- **Message Delivery**: New messages appear within 3 seconds
- **Uptime**: 99.9% reliability target
- **Scalability**: Built with performance in mind for production use

## Installation & Setup

### Prerequisites

- Python 3.8 or higher
- pip (Python package installer)

### Step 1: Clone the Repository

```bash
git clone <repository-url>
cd chat-app
```

### Step 2: Create Virtual Environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the Application

```bash
python app.py
```

The application will start on `http://localhost:5000`

## Usage

### Getting Started

1. **Register**: Create a new account with username, email, and password
2. **Login**: Sign in with your credentials
3. **Create Rooms**: Build new chat rooms for different topics
4. **Join Rooms**: Click on any room to start chatting
5. **Send Messages**: Type and send messages in real-time

### Features Walkthrough

- **Chat Rooms**: Each room is a separate conversation space
- **Real-Time Updates**: Messages appear instantly for all users in the room
- **User Status**: See who's currently online
- **Typing Indicators**: Know when someone is composing a message
- **Message History**: Previous messages are loaded when joining a room

## Project Structure

```
chat-app/
├── app.py                 # Main Flask application
├── requirements.txt       # Python dependencies
├── templates/            # HTML templates
│   ├── base.html        # Base template with navigation
│   ├── index.html       # Landing page
│   ├── register.html    # User registration
│   ├── login.html       # User login
│   └── chat.html        # Main chat interface
├── chat.db              # SQLite database (created automatically)
└── README.md            # This file
```

## API Endpoints

### Authentication
- `POST /register` - User registration
- `POST /login` - User login
- `GET /logout` - User logout

### Chat Rooms
- `GET /api/rooms` - List all chat rooms
- `POST /api/rooms` - Create new chat room
- `GET /api/rooms/<id>/messages` - Get messages for a room

### WebSocket Events
- `connect` - User connects to server
- `disconnect` - User disconnects from server
- `join_room` - User joins a chat room
- `leave_room` - User leaves a chat room
- `send_message` - User sends a message
- `typing` - User typing indicator

## Database Schema

### Users Table
- `id`: Primary key
- `username`: Unique username
- `email`: Unique email address
- `password_hash`: Hashed password
- `created_at`: Account creation timestamp
- `is_online`: Current online status
- `last_seen`: Last activity timestamp

### Chat Rooms Table
- `id`: Primary key
- `name`: Room name
- `description`: Room description
- `created_by`: User ID who created the room
- `created_at`: Room creation timestamp
- `is_private`: Private room flag

### Messages Table
- `id`: Primary key
- `content`: Message text
- `user_id`: User who sent the message
- `room_id`: Room where message was sent
- `timestamp`: Message timestamp

## Security Features

- **Password Hashing**: Bcrypt encryption for secure password storage
- **Session Management**: Flask-Login handles user sessions
- **Input Validation**: Form validation and sanitization
- **SQL Injection Protection**: SQLAlchemy ORM prevents SQL injection
- **CSRF Protection**: Built-in CSRF protection with Flask-WTF

## Customization

### Styling
The application uses modern CSS with glassmorphism effects. You can customize:
- Color scheme in `templates/base.html`
- Layout and spacing in individual template files
- Responsive breakpoints for mobile devices

### Features
- Add file sharing capabilities
- Implement private messaging
- Add message reactions
- Create user profiles
- Add admin panel for room management

## Deployment

### Production Considerations

1. **Database**: Use PostgreSQL or MySQL instead of SQLite
2. **Web Server**: Deploy behind Nginx or Apache
3. **Process Manager**: Use Gunicorn or uWSGI
4. **Environment Variables**: Set proper secret keys and database URLs
5. **SSL**: Enable HTTPS for production

### Environment Variables

```bash
export FLASK_ENV=production
export SECRET_KEY=your-secure-secret-key
export DATABASE_URL=postgresql://user:pass@localhost/dbname
```

## Troubleshooting

### Common Issues

1. **Port Already in Use**: Change port in `app.py` or kill existing process
2. **Database Errors**: Delete `chat.db` and restart (will recreate database)
3. **WebSocket Issues**: Ensure all dependencies are properly installed
4. **Template Errors**: Check that all template files are in the `templates/` directory

### Debug Mode

For development, the app runs in debug mode by default. For production, set:
```python
socketio.run(app, debug=False, host='0.0.0.0', port=5000)
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## License

This project is open source and available under the MIT License.

## Support

For support or questions:
- Create an issue in the repository
- Check the troubleshooting section
- Review the Flask and Socket.IO documentation

## Future Enhancements

- **Mobile App**: Native iOS/Android applications
- **Voice/Video**: WebRTC integration for calls
- **File Sharing**: Upload and share files
- **End-to-End Encryption**: Enhanced message security
- **Push Notifications**: Browser and mobile push notifications
- **User Groups**: Create and manage user groups
- **Message Search**: Search through message history
- **Message Editing**: Edit and delete messages
- **Read Receipts**: See when messages are read
- **Message Threading**: Reply to specific messages

---

**Built with ❤️ using Python Flask and modern web technologies**
