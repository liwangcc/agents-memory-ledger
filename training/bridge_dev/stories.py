"""Fresh fictitious development stores. Each block contains records followed by separate probes.
The final reference is the answer-bearing record. Earlier ones are required context.
"""
from datetime import date, timedelta
from random import Random

STORIES = [
"""Iris: I go by Finch.
Iris: I took charge of the "lantern parade" this spring.
Iris: It will start at the west fountain, just after dusk.
Lee: The choir still gathers by the west fountain.
Iris: We hired a percussion group called cedar beat for the parade.
Moss: The tour manager for cedar beat is the only person collecting their equipment. Her name is Nell.
Nell: For all my equipment pickups I drive a mint green van.
Lee: The park lighting comes from thistle works.
Jo: The return slot for thistle works is behind the bakery.
Bo: Behind the bakery, the small hatch is marked with a ceramic fish.
Iris: My personal contribution to the costume fund was forty dollars.
Iris: The lantern parade meeting point is changing to the south pier. The fountain is fenced off now.
Lee: We printed the summer brochures at the "cobalt press".
Lee: They refused glossy paper because their rollers were jammed.
Iris: Our music rehearsal starts at six on Tuesdays.
Iris: Music rehearsal now starts at half past seven, still on Tuesdays.
Iris: I go by Dove.
Iris: I returned the spare drum to the attic.
Jo: The booth's lunch budget is eighty dollars.
Lee: The bicycle parade rehearses on Fridays at the museum.
---
coref 2,3 Where was the lantern parade first supposed to start?
coref 13,14 What kept cobalt press from doing a glossy run?
alias 11 How much did Finch personally put toward costumes?
alias 18 Where did Dove put the extra drum?
bridge 5,6,7 What color vehicle should we expect when the parade musicians collect their gear?
bridge 8,9,10 Which symbol identifies the place to return the park lighting?
bridge 5,6 Who handles equipment pickup for the percussion group we hired?
bridge 8,9 Where do the park lights go back?
update 3,12 How has the lantern parade starting point changed since the first plan?
update 15,16 What are the earlier and revised start times for music practice?
direct 4 Where does the choir meet?
direct 19 What was set aside for lunch at the booth?
empty How much was Finch paid for running the parade?
empty Who repaired the rollers at cobalt press?
empty At what time does the percussion van arrive?
empty Which company built the fence around the fountain?
empty Did Dove buy a new flute?
empty What did the choir director order for lunch?""",
"""Theo: My nickname is Reed.
Theo: I bought an old field recorder called "nightjar".
Pam: I packed spare maps for the hike.
Theo: Its left microphone crackles whenever it rains.
Eli: Our bird census recordings are backed up at blue vault.
Dana: The offsite custodian for blue vault works at the elm depot.
Pam: Visitors to the elm depot must bring a printed letter.
Theo: The trail camera was lent to us by wild fern labs.
Dana: Repairs for wild fern labs go through the lowland workshop.
Eli: The lowland workshop shuts down every Monday for staff training.
Theo: I replaced the batteries with rechargeable cells.
Theo: The bat survey originally covered the lower marsh.
Dana: We hold the weekly safety briefing at the fire tower.
Theo: The bat survey has shifted upriver to the pine ridge.
Dana: From this week the safety briefing is online only.
Pam: I unwrapped the "fog bell" sensor at camp.
Pam: It came without a mounting bracket.
Theo: The animal I most enjoy tracking is the otter.
Eli: The habitat workshop starts on Thursday.
Dana: Our recording budget covers two portable drives.
---
coref 2,4 What fault shows up on nightjar in wet weather?
coref 16,17 Which part was missing from the fog bell shipment?
alias 11 What kind of batteries did Reed switch to?
alias 18 Which animal does Reed most like to follow?
bridge 5,6,7 What should I carry to visit the custodian of the bird census backups?
bridge 8,9,10 Which day should I avoid taking the loaned trail camera in for repairs?
bridge 5,6 Where is the person responsible for the bird recordings offsite based?
bridge 8,9 Which workshop services our trail camera lender?
update 12,14 Which areas did the bat survey cover initially and now?
update 13,15 Where was the weekly safety talk before it went online, and how is it held now?
direct 3 Who brought extra maps?
direct 20 How many portable drives can the recording budget cover?
empty Where did Reed order rechargeable cells?
empty What is the custodian's phone number?
empty What percentage of the bats were tagged?
empty Why was the fire tower closed?
empty When did the trail camera warranty expire?
empty Which microphone brand does the bird census team recommend?""",
"""Ada: I go by Clover.
Ada: I borrowed the "sun porch" loom from a neighbor.
Ada: It needs a fresh drive belt before I can weave.
Sol: Our handwoven scarves are sold through bay studio.
Ken: Bay studio sends all its online orders with orchid courier.
Jan: Orchid courier requires a diagonal stripe on fragile parcels.
Ada: The wool for my blankets is grown on birch farm.
Ken: The annual birch farm open day is hosted at quarry hall.
Jan: The only step-free approach to quarry hall is across the footbridge.
Sol: We first priced the beginner weaving course at thirty dollars.
Ada: My apron design won a brass medal.
Ken: Our knitting circle used to gather on Wednesdays.
Ada: I finished the "salt meadow" quilt yesterday.
Sol: The dye workshop includes lunch.
Ada: Its border is made of recycled linen.
Sol: We cut the beginner weaving fee to twenty dollars.
Ken: Knitting circle has moved to Saturday mornings.
Ada: My sewing kit stays in a biscuit tin.
Jan: The craft fair accepts cash only.
Ken: The workroom rent rose this week.
---
coref 2,3 What needs replacing on the sun porch loom?
coref 13,15 Where did the material around the edge of the salt meadow quilt come from?
alias 11 What prize did Clover get for the apron?
alias 18 What container does Clover use for sewing supplies?
bridge 4,5,6 How should fragile online orders for our handwoven scarves be marked for delivery?
bridge 7,8,9 How could someone who cannot climb steps get to the open day of my blanket wool supplier?
bridge 4,5 Who delivers the web purchases from the studio selling our scarves?
bridge 7,8 Where is the open day for the farm that grows my blanket wool?
update 10,16 What was the price reduction on the introductory weaving course?
update 12,17 On what days did the knitting group meet before and after the change?
direct 14 Is food included in the dye workshop?
direct 19 How can I pay at the craft fair?
empty Who designed the medal awarded to Clover?
empty What does the neighboring loom owner do for a living?
empty How long is the footbridge?
empty Who is teaching the beginner weaving course?
empty Which dye was used on the apron?
empty Who runs the knitting circle's mailing list?""",
"""Noel: My nickname is Kite.
Noel: I restored the old camera nicknamed "blue hour".
Noel: Its shutter still sticks in the cold.
Uma: The underwater film reels belong to the salt archive.
Ren: The salt archive is moving its collection to marble court.
Sai: The loading platform at marble court can take up to seven crates at once.
Noel: We commissioned the opening credits from west wind design.
Uma: The lead illustrator for west wind design is Dina.
Dina: I sign my illustrations with a tiny crescent.
Noel: My first public screening was in a school cafeteria.
Ren: The community cinema used to start the matinee at noon.
Sai: We planned two outdoor screenings this year.
Uma: My next short film is "paper boats".
Uma: It has no dialogue because the sound files were corrupted.
Ren: The cinema matinee is now at two in the afternoon.
Sai: Our revised schedule has five open-air screenings.
Noel: I use a grey blanket as a backdrop.
Dina: The poster was inspired by a ferry crossing.
Sai: The auditorium has ten rows of seats.
Uma: The local radio interview lasts half an hour.
---
coref 2,3 What still goes wrong with blue hour when the temperature drops?
coref 13,14 Why is paper boats silent?
alias 10 Where did Kite first show a film in public?
alias 17 How does Kite improvise a background?
bridge 4,5,6 How many crates fit at once at the new home of the underwater reels?
bridge 7,8,9 How can I recognize the signature of the lead artist on our opening credits?
bridge 4,5 Which building will house the collection that owns the underwater footage?
bridge 7,8 Who leads illustration at the company hired for the opening titles?
update 11,15 Compare the old and current matinee times at the community cinema.
update 12,16 How many outdoor showings were in each version of the schedule?
direct 18 What inspired the poster design?
direct 20 How long is the radio appearance?
empty What was the ticket price at Kite's first screening?
empty Which camera shop supplied the shutter?
empty How heavy is a crate of reels?
empty How much was the lead illustrator paid?
empty When is paper boats being released?
empty Which school hosted a film festival last winter?""",
"""Jade: I go by Fern.
Jade: My new kayak is the "river moth".
Jade: It has a crack under the rear seat.
Ben: The beginner paddling clinic uses equipment rented from anchor shed.
Gus: Anchor shed sends damaged equipment to granite quay.
Bea: Work orders at granite quay must be filed on yellow cards.
Jade: I get my tide forecasts from the small island observatory.
Gus: The small island observatory broadcasts through pine radio.
Ben: Pine radio gives its daily marine report just before sunrise.
Jade: I always pack dried apricots on long trips.
Bea: The race buoy was initially set beside the pier.
Ben: Our rescue class had a limit of eight participants.
Jade: I took the ferry named "morning mist".
Bea: The new life jackets are orange.
Jade: It was delayed by thick fog at the harbor.
Ben: The rescue class now has room for twelve people.
Bea: We relocated the race buoy to the lighthouse.
Jade: I keep my paddle in the laundry room.
Gus: The regatta raised funds for the library.
Bea: The clubhouse has two outdoor showers.
---
coref 2,3 Where is the damage on the river moth?
coref 13,15 What caused the morning mist delay?
alias 10 What fruit goes in Fern's bag on longer journeys?
alias 18 Where is Fern's paddle kept?
bridge 4,5,6 What paperwork is needed at the repair site used by the clinic's equipment rental company?
bridge 7,8,9 When is the marine bulletin on the station carrying my tide forecaster's broadcasts?
bridge 4,5 Where should broken gear from the beginner clinic be sent?
bridge 7,8 Which broadcaster carries the reports of my source for tide predictions?
update 11,17 Where was the race marker at first and where was it moved?
update 12,16 How has the enrollment cap for rescue training changed?
direct 19 What cause did the regatta support?
direct 20 How many outside showers does the clubhouse have?
empty Who sold Fern the kayak?
empty How much did it cost to repair the seat?
empty How long did the fog delay last?
empty What is the monthly radio subscription price?
empty What was the regatta winner's name?
empty What brand are the new life jackets?""",
"""Lena: My nickname is Moss.
Lena: Our new hand grinder is called "chestnut".
Lena: It came with a loose handle that I tightened myself.
Ted: The sourdough tasting uses flour from ember mill.
Mel: Ember mill buys its grain from pear valley.
Dot: Pear valley rotates wheat with lentils.
Lena: We sourced the tasting spoons from red clay ceramics.
Mel: Red clay ceramics takes returns via fern lane market.
Ted: The returns counter at fern lane market is next to the florist.
Lena: I learned bread baking from my grandfather.
Dot: The tasting menu previously had six varieties.
Mel: Evening pickups used to take place at the side window.
Ted: The newest item on the menu is "winter crown".
Ted: It contains candied ginger and orange zest.
Dot: The updated tasting menu features four varieties.
Mel: All evening orders must now be collected at the rear door.
Lena: I prefer writing recipes in pencil.
Ted: The bakery donated bread to the night shelter.
Mel: The coffee beans arrived in burlap sacks.
Dot: The afternoon shift begins at three.
---
coref 2,3 What did the owner have to fix on chestnut after delivery?
coref 13,14 What gives winter crown its flavor?
alias 10 Who taught Moss to bake bread?
alias 17 What does Moss use to jot down recipes?
bridge 4,5,6 What crop alternates with wheat at the grain source behind the sourdough tasting?
bridge 7,8,9 Which shop is next to the counter where I can return the tasting spoons?
bridge 4,5 Where does the supplier of the tasting flour buy grain?
bridge 7,8 Through which market can we return the sample spoons?
update 11,15 What were the earlier and later counts of varieties on the tasting menu?
update 12,16 Where were evening orders collected before the latest change and where now?
direct 18 Who received the donated bread?
direct 20 When does the afternoon shift start?
empty When did Moss first sell bread?
empty What is the price of a new grinder handle?
empty How large is the field used for lentils?
empty Which flowers are sold at the florist?
empty How many grams of ginger go into winter crown?
empty When does the tasting menu switch to summer fruit?"""
]

DISTRACTORS = [
    ("Hana", "the woodworking guild", "silver mill", "tin yard", "a wheeled cart"),
    ("Ivan", "the park volunteers", "fir house", "boulder dock", "a wide basket"),
    ("Rosa", "the student club", "oak lodge", "sunset depot", "a white trailer"),
    ("Gail", "the weekend market", "sky barn", "brass terminal", "a small truck"),
    ("Omar", "the orchestra", "candle loft", "quartz point", "a wooden crate"),
    ("Will", "the charity auction", "ivy court", "meadow square", "a folded blanket"),
    ("Ella", "the greenhouse", "cotton shed", "rush meadow", "a packing slip"),
    ("Fred", "the book club", "lake cabin", "snow field", "a parcel label"),
]


def build(index):
    records, probes = STORIES[index].split("\n---\n")
    lines = records.splitlines()
    assert len(lines) == 20
    random = Random(1920 + index)
    distractors = DISTRACTORS.copy()
    random.shuffle(distractors)
    for person, client, firm, site, equipment in distractors:
        lines.extend([f"{person}: For {client} we hire {firm} to handle equipment pickups and returns.",
                      f"{person}: {firm.capitalize()} moved its workshop to {site}.",
                      f"{person}: Anyone visiting {site} for a delivery should bring {equipment}.",
                      f"{person}: The revised schedule for {client} now lists two dates instead of three."])
    # Opaque titles. Preserve chronological order but vary IDs and distractor order between stores.
    keys = [f"N{n:04}" for n in random.sample(range(1000, 9900), len(lines))]
    texts = {k: f"{date(2025, 3, 1)+timedelta(days=i)} {line}" for i, (k, line) in enumerate(zip(keys, lines))}
    rows = []
    for probe in probes.splitlines():
        kind, q = probe.split(" ", 1)
        refs = []
        if kind != "empty":
            numbers, q = q.split(" ", 1)
            refs = [keys[int(j)-1] for j in numbers.split(",")]
        rows.append(dict(q=q, kind=kind, refs=refs))
    assert len(rows) == 18
    return texts, rows
