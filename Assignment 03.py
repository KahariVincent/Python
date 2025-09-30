1. classify_number Function

def classify_number():
    while True:
        try:
            num = int(input("Enter an integer: "))
            if num > 0:
                return "Positive"
            elif num < 0:
                return "Negative"
            else:
                return "Zero"
        except ValueError:
            print("Invalid input. Please enter a valid integer.")


2. calculate_average Function

def calculate_average(*args):
    """
    Calculate the average of a variable number of arguments.

    Parameters:
    *args: A variable number of numeric arguments.

    Returns:
    float: The average of the provided numbers.
    """
    if not args:
        return 0
    return sum(args) / len(args)


3. User Input with Error Handling


def get_valid_number():
    while True:
        try:
            number = float(input("Enter a number: "))
            return number
        except ValueError:
            print("Invalid input. Please enter a valid number.")


4. Write and Read Names from a File

def write_and_read_names(names):
    with open('names.txt', 'w') as file:
        for name in names:
            file.write(f"{name}\n")

    with open('names.txt', 'r') as file:
        for line in file:
            print(line.strip())


5. Convert Celsius to Fahrenheit

celsius_temps = [0, 20, 37, 100]
fahrenheit_temps = list(map(lambda c: c * 9/5 + 32, celsius_temps))
print(fahrenheit_temps)


6. divide_numbers Function with Error Handling


def divide_numbers(numerator, denominator):
    try:
        result = numerator / denominator
        return result
    except ZeroDivisionError:
        print("Error: Cannot divide by zero.")



7. Custom Exception Class
class NegativeNumberError(Exception):
    pass

def check_positive(number):
    if number < 0:
        raise NegativeNumberError("Negative numbers are not allowed.")

# Demonstration
try:
    check_positive(-5)
except NegativeNumberError as e:
    print(e)



8. Generate Random Integers and Calculate Average

import random

def generate_random_numbers():
    numbers = [random.randint(1, 100) for _ in range(10)]
    average = sum(numbers) / len(numbers)
    print(f"Generated Numbers: {numbers}, Average: {average}")

generate_random_numbers()

9. Regular Expressions Tasks

import re

# I. Extract email addresses
def extract_emails(text):
    return re.findall(r'\b[\w.%+-]+@[\w.-]+\.[a-zA-Z]{2,}\b', text)

# II. Validate date
def validate_date(date_str):
    return bool(re.match(r'^\d{4}-\d{2}-\d{2}$', date_str))

# III. Replace a word
def replace_word(text, old_word, new_word):
    return re.sub(old_word, new_word, text)

# IV. Split by non-alphanumeric characters
def split_non_alphanumeric(text):
    return re.split(r'\W+', text)


10. Simple Client-Server Program

Server

import socket


def start_server():
    server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_socket.bind(('localhost', 12345))
    server_socket.listen(1)

    print("Server listening...")
    conn, addr = server_socket.accept()
    print(f"Connection from {addr}")
    conn.sendall(b"Hello from server!")
    conn.close()


start_server()


Client

import socket


def start_client():
    client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    client_socket.connect(('localhost', 12345))

    message = client_socket.recv(1024)
    print(message.decode())
    client_socket.close()


start_client()


11. API and SQLite Connection
API Explanation:
An API (Application Programming Interface) allows different software applications to communicate.
To make a GET request using the requests library:

import requests

response = requests.get('https://api.example.com/data')
data = response.json()  # Assuming the API returns JSON



SQLite Connection:

Import sqlite3: Import the SQLite module.
Connect to Database: Use sqlite3.connect('database.db') to create or connect to a database file.
Create a Cursor: Get a cursor object using connection.cursor().
Execute SQL Commands: Use the cursor to execute SQL commands.
Commit Changes: Use connection.commit() to save changes.
Close Connection: Finally, close the connection using connection.close().