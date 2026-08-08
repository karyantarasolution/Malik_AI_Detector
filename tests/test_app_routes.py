import unittest

from app import app, get_db
from database.db_init import init_db


class AppAuthTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        init_db()

    def setUp(self):
        self.client = app.test_client()
        app.config['TESTING'] = True

    def test_login_admin_redirects_to_dashboard(self):
        response = self.client.post(
            '/login',
            data={'username': 'admin', 'password': 'admin123'},
            follow_redirects=False,
        )

        self.assertEqual(response.status_code, 302)
        self.assertEqual(response.headers['Location'], '/dashboard')

    def test_dashboard_requires_login(self):
        response = self.client.get('/dashboard', follow_redirects=False)

        self.assertEqual(response.status_code, 302)
        self.assertEqual(response.headers['Location'], '/login')

    def test_register_user_and_login(self):
        response = self.client.post(
            '/login',
            data={'form_type': 'register', 'register_username': 'new_user', 'register_password': 'newpass123', 'confirm_password': 'newpass123'},
            follow_redirects=False,
        )

        self.assertEqual(response.status_code, 200)

        login_response = self.client.post(
            '/login',
            data={'username': 'new_user', 'password': 'newpass123'},
            follow_redirects=False,
        )

        self.assertEqual(login_response.status_code, 302)
        self.assertEqual(login_response.headers['Location'], '/dashboard')

    def test_guest_alias_login(self):
        response = self.client.post(
            '/login',
            data={'username': 'user_guest', 'password': 'guest123'},
            follow_redirects=False,
        )

        self.assertEqual(response.status_code, 302)
        self.assertEqual(response.headers['Location'], '/dashboard')


if __name__ == '__main__':
    unittest.main()
