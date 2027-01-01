-- Auto blip for the H-pattern shifter. The game only blips for the paddles, so this adds the throttle itself.
-- The game uses whichever is higher, this or the pedal, and nothing else about the controls is changed.

local Blip = require('blip')

local GREY = rgbm(1, 1, 1, 0.55)
local NO_LIMITER = 1e6

local car = ac.getCar(0)
local sim = ac.getSim()
local settings = ac.storage({ on = true })
local controls = nil
local assists = nil

local function readRatios()
  local data = ac.INIConfig.carData(0, 'drivetrain.ini')
  local ratios = {}
  for gear = 1, data:get('GEARS', 'COUNT', 0) do
    local ratio = data:get('GEARS', 'GEAR_' .. gear, 0)
    if ratio > 0 then ratios[gear] = ratio end
  end
  return ratios
end

local blip = Blip.new(readRatios(), car.rpmLimiter > 0 and car.rpmLimiter or NO_LIMITER)

local function readAssists()
  assists = ac.getAssists()
end

-- Why it is not blipping, or nil if it is ready to. It follows the game's own assist, so a server that does
-- not allow auto blip does not get it from here.
local function idleReason()
  if not settings.on then return 'Off' end
  if not assists then return 'No driving controls in this session' end
  if not assists.autoBlip then return 'Auto blip is off in the assists' end
  if not sim.controlsWithShifter then return 'H-shifter not in use' end
  if not blip.clutchUp then return 'Waiting: accelerate in one gear' end
end

local function addGas(gas)
  if not controls then
    if gas == 0 then return end
    controls = ac.overrideCarControls(0)
    if not controls then return end
    -- Everything but the throttle is left to the driver.
    controls.steer = math.huge
    controls.brake = 0
    controls.handbrake = 0
    controls.clutch = 1
    controls.requestedGearIndex = 0
    controls.kers = ac.CarControlsInput.Flag.Skip
    controls.mguhMode = -1
  end
  controls.gas = gas
end

function script.update(dt)
  if not sim.isLive or not car.isUserControlled or car.isAIControlled then return addGas(0) end
  if not assists then readAssists() end
  local gas = blip:update(dt, {
    gear = car.gear, clutch = car.clutch, gas = car.gas, brake = car.brake, rpm = car.rpm, speed = car.speedKmh })
  addGas(idleReason() and 0 or gas)
end

function script.windowMain()
  if ui.checkbox('Blip on H-shifter downshifts', settings.on) then settings.on = not settings.on end
  ui.textColored(idleReason() or 'Ready', GREY)
  local last = blip.last
  if last then
    ui.textColored(string.format('Last: %d to %d, %.0f rpm of %.0f', last.from, last.to, last.rpm, last.needed), GREY)
  end
end

ac.onAssistsChanged(readAssists)
ac.onRelease(function() addGas(0) end)
