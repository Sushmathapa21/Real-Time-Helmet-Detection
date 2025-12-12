from playsound import playsound

def play_success_sound (sound_file_path):

    try:
        playsound(sound_file_path)
    except Exception as e:
        print(f"error playing sound {e}")
