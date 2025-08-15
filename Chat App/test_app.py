#!/usr/bin/env python3
"""
Basic test script for the Real-Time Chat Application
"""

import unittest
import tempfile
import os
from app import app, db, User, ChatRoom, Message

class ChatAppTestCase(unittest.TestCase):
    """Test case for the chat application"""
    
    def setUp(self):
        """Set up test database"""
        self.db_fd, self.db_path = tempfile.mkstemp()
        app.config['SQLALCHEMY_DATABASE_URI'] = f'sqlite:///{self.db_path}'
        app.config['TESTING'] = True
        app.config['WTF_CSRF_ENABLED'] = False
        
        self.app = app.test_client()
        self.app_context = app.app_context()
        self.app_context.push()
        
        db.create_all()
    
    def tearDown(self):
        """Clean up test database"""
        db.session.remove()
        db.drop_all()
        self.app_context.pop()
        os.close(self.db_fd)
        os.unlink(self.db_path)
    
    def test_home_page(self):
        """Test home page loads"""
        response = self.app.get('/')
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'Real-Time Chat Application', response.data)
    
    def test_register_page(self):
        """Test registration page loads"""
        response = self.app.get('/register')
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'Create Account', response.data)
    
    def test_login_page(self):
        """Test login page loads"""
        response = self.app.get('/login')
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'Welcome Back', response.data)
    
    def test_user_registration(self):
        """Test user registration"""
        response = self.app.post('/register', data={
            'username': 'testuser',
            'email': 'test@example.com',
            'password': 'testpass123'
        }, follow_redirects=True)
        
        self.assertEqual(response.status_code, 200)
        
        # Check if user was created
        user = User.query.filter_by(username='testuser').first()
        self.assertIsNotNone(user)
        self.assertEqual(user.email, 'test@example.com')
    
    def test_duplicate_username(self):
        """Test duplicate username registration"""
        # Create first user
        user1 = User(
            username='testuser',
            email='test1@example.com',
            password_hash='hash1'
        )
        db.session.add(user1)
        db.session.commit()
        
        # Try to create second user with same username
        response = self.app.post('/register', data={
            'username': 'testuser',
            'email': 'test2@example.com',
            'password': 'testpass123'
        }, follow_redirects=True)
        
        self.assertEqual(response.status_code, 200)
        
        # Check that only one user exists
        users = User.query.filter_by(username='testuser').all()
        self.assertEqual(len(users), 1)
    
    def test_chat_room_creation(self):
        """Test chat room creation"""
        # Create a user first
        user = User(
            username='testuser',
            email='test@example.com',
            password_hash='hash1'
        )
        db.session.add(user)
        db.session.commit()
        
        # Create a room
        room = ChatRoom(
            name='Test Room',
            description='A test room',
            created_by=user.id
        )
        db.session.add(room)
        db.session.commit()
        
        # Check if room was created
        created_room = ChatRoom.query.filter_by(name='Test Room').first()
        self.assertIsNotNone(created_room)
        self.assertEqual(created_room.created_by, user.id)
    
    def test_message_creation(self):
        """Test message creation"""
        # Create user and room
        user = User(
            username='testuser',
            email='test@example.com',
            password_hash='hash1'
        )
        db.session.add(user)
        
        room = ChatRoom(
            name='Test Room',
            description='A test room',
            created_by=user.id
        )
        db.session.add(room)
        db.session.commit()
        
        # Create a message
        message = Message(
            content='Hello, world!',
            user_id=user.id,
            room_id=room.id
        )
        db.session.add(message)
        db.session.commit()
        
        # Check if message was created
        created_message = Message.query.filter_by(content='Hello, world!').first()
        self.assertIsNotNone(created_message)
        self.assertEqual(created_message.user_id, user.id)
        self.assertEqual(created_message.room_id, room.id)

def run_tests():
    """Run all tests"""
    print("🧪 Running Chat Application Tests...")
    print("-" * 50)
    
    # Create test suite
    suite = unittest.TestLoader().loadTestsFromTestCase(ChatAppTestCase)
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Print results
    print("-" * 50)
    if result.wasSuccessful():
        print("✅ All tests passed!")
        return 0
    else:
        print(f"❌ {len(result.failures)} tests failed")
        print(f"❌ {len(result.errors)} tests had errors")
        return 1

if __name__ == '__main__':
    exit_code = run_tests()
    exit(exit_code)
