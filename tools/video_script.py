"""Narration of the project video: one line per scene (scene key, text)."""
SCENES = [
    ("title", "How much electricity will a home need tomorrow, hour by hour?"),
    ("data", "We used two million minute readings from one home near Paris. Demand climbs in winter, and peaks every evening."),
    ("pipeline", "At midnight, we use only what is known: yesterday, last week, the calendar. Everything runs in one pipeline, so nothing leaks from the future."),
    ("split", "We train on 2007 to 2009, and lock 2010 away as the final test."),
    ("clusters", "K-means found four kinds of days: workdays, home days, big winter days, and quiet summer days."),
    ("models", "Nine models raced. A support vector regressor won: twenty-five percent better than saying tomorrow equals today."),
    ("forecast", "Quantile LightGBM adds a ninety percent band. On this February day, every hour falls inside it."),
    ("extras", "Two more models label each hour from low to peak, and split the energy by appliance."),
    ("conclusion", "On noisy household data, a smooth model and an honest uncertainty band matter most. Try it live on Hugging Face."),
]
VOICE = "en-US-AndrewNeural"
RATE = "+10%"
