from furhat_remote_api import FurhatRemoteAPI
furhat = FurhatRemoteAPI("localhost")
available_gestures = furhat.get_gestures()
print([g.name for g in available_gestures])
furhat.say(text="Hello, I will now perform a gesture.", blocking=True)
furhat.gesture(name="Smile", blocking=True)