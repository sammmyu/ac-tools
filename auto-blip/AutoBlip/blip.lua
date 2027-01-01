-- Decides how much throttle a downshift needs. No calls to the game in here, so it can be run against a
-- telemetry recording (tests/replay.py).

local PRESSED = 0.5       -- share of clutch travel past which the engine is taken to be free of the wheels
local BRAKING = 0.05      -- clutch down with more brake than this is taken as the start of a downshift
local COASTING = 0.5      -- m/s2: gaining speed faster than this, a clutch press is an upshift
local ACCEL_TIME = 0.25   -- seconds the acceleration is averaged over
local MIN_SPEED = 25      -- km/h, so stopping with the clutch down does not rev the engine
local LONGEST = 1         -- seconds of throttle in one shift before giving up
local FULL_GAS_GAP = 600  -- rpm short of the target at which the throttle is fully open
local LIMITER_GAP = 150   -- rpm kept clear of the limiter
local LEARN_TIME = 0.5    -- seconds on the throttle in one gear before the clutch reading is believed

local Blip = {}
Blip.__index = Blip

-- ratios[n] is the ratio of gear n.
function Blip.new(ratios, limiter)
  return setmetatable({ ratios = ratios, limiter = limiter, steady = 0, accel = 0 }, Blip)
end

-- CSP's notes contradict each other on which end of the clutch value is the pedal being down. Nobody
-- accelerates for long with the clutch in, so whatever it reads then is the pedal being up.
function Blip:learnClutch(dt, s)
  local atEnd = s.clutch < 0.05 or s.clutch > 0.95
  local driving = atEnd and s.gas > 0.5 and s.gear > 0 and s.gear == self.steadyGear
    and s.speed > MIN_SPEED and s.speed > (self.steadySpeed or 0)
  self.steady = driving and self.steady + dt or 0
  self.steadyGear, self.steadySpeed = s.gear, s.speed
  if self.steady > LEARN_TIME then self.clutchUp = s.clutch > 0.5 and 1 or 0 end
end

-- What the engine would turn at in another gear at the speed the clutch went down.
function Blip:revsIn(gear)
  return self.from.rpm * self.ratios[gear] / self.ratios[self.from.gear]
end

-- The gear being changed down to, or nil if this is not a downshift. Waiting for the lever to reach the gear
-- leaves too little time for the engine to speed up, so until then it is a guess: under braking it is the next
-- gear down, and off the brake too if the car is not gaining speed and the engine has the revs to spare.
function Blip:lowerGear(s)
  if s.gear > 0 and s.gear ~= self.from.gear then return s.gear < self.from.gear and s.gear or nil end
  local guess = self.from.gear - 1
  if self.entered or not self.ratios[guess] then return nil end
  if s.brake > BRAKING then return guess end
  return self.from.accel < COASTING and self:revsIn(guess) < self.limiter and guess or nil
end

-- s: gear, clutch, gas, brake, rpm, speed in km/h. Returns the throttle to add, from 0 to 1.
function Blip:update(dt, s)
  if not self.clutchUp then self:learnClutch(dt, s) end
  if not self.clutchUp then return 0 end

  if math.abs(s.clutch - self.clutchUp) <= PRESSED then
    if self.speed and dt > 0 then
      local share = math.min(1, dt / ACCEL_TIME)
      self.accel = self.accel + ((s.speed - self.speed) / 3.6 / dt - self.accel) * share
    end
    self.speed = s.speed
    if self.ratios[s.gear] then
      self.from = { gear = s.gear, rpm = s.rpm, speed = s.speed, accel = self.accel }
    end
    self.spent, self.entered = 0, false
    return 0
  end
  self.speed = s.speed
  if not self.from or self.from.speed < MIN_SPEED or s.speed < MIN_SPEED then return 0 end
  if s.gear > 0 and s.gear ~= self.from.gear then self.entered = true end

  local to = self:lowerGear(s)
  if not to or not self.ratios[to] or self.spent > LONGEST then return 0 end
  self.spent = self.spent + dt

  local needed = self:revsIn(to) * s.speed / self.from.speed
  local target = math.min(needed, self.limiter - LIMITER_GAP)
  self.last = { from = self.from.gear, to = to, needed = needed, rpm = s.rpm }
  return math.max(0, math.min(1, (target - s.rpm) / FULL_GAS_GAP))
end

return Blip
