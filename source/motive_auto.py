import pyautogui
import time
app_name = "Motive Batch Processor.exe"

try:
    # Replace "start" with the appropriate command for your platform.
    pyautogui.press('win')  # Press the Windows key to open the Start menu.
    pyautogui.write(app_name)  # Type the application name.
    pyautogui.press('enter')  # Press Enter to run the application.
except Exception as e:
    print(f"Error opening the application: {e}")
    exit(1)
'''
time.sleep(5)
keyword = "select"
screen = pyautogui.screenshot()
region = (0, 0, screen.width, screen.height)
location = pyautogui.locateOnScreen(keyword + ".png", region=region)
if location:
    x, y, width, height = location
    click_x = x + width // 2
    click_y = y + height // 2
    pyautogui.click(click_x, click_y)
else:
    print(f"Keyword '{keyword}' not found on the screen.")'''