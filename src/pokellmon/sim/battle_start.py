"""The start of a live battle, kept so a search can recreate it.

A ``Battle`` is a Python generator and cannot be copied, so a solver that
wants to try several actions from one menu decision has to replay the battle
from its start. This records everything that construction read before the
battle's first menu: the player's party, the bag, the RNG seed, the wild mon
(or the trainer's party specification), and the constructor arguments; then
every choice the battle was given, so ``factory()`` plus ``prefix`` lands on
the same state again.

``SimGame.begin_battle`` fills one in for every battle (bookkeeping only: no
game mechanic reads it) and ``SimGame._battle_choose`` appends to its prefix.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field


@dataclass
class BattleStart:
    index: int                 # 0-based: game.battles before this one began
    wild: bool
    player: list               # Mon copies, as they were before the battle
    bag: dict                  # item id -> quantity
    rng_seed: int
    kwargs: dict               # badges, player_name
    trainer: dict = field(default_factory=dict)   # name, female, party, fields
    enemy: list = field(default_factory=list)     # the enemy party at the menu
    prefix: list = field(default_factory=list)    # choices given to Battle.act

    @classmethod
    def capture(cls, game, bag: dict) -> "BattleStart":
        """The inputs ``make(bag)`` is about to read, before it runs."""
        person = getattr(game, "battle_person", None)
        trainer = {} if person is None else {
            "name": person.name, "female": bool(person.female),
            "party": tuple(person.party), "items": tuple(person.items)}
        return cls(index=game.battles, wild=person is None,
                   player=copy.deepcopy(game.mons or []),
                   bag=dict(bag), rng_seed=game.rng.seed,
                   kwargs=dict(game.battle_kwargs()), trainer=trainer)

    def finish(self, battle) -> None:
        """What only the built battle knows: its enemy party and arguments."""
        self.wild = not battle.trainer
        self.enemy = copy.deepcopy(battle.enemy_party)
        if not self.wild:
            self.trainer.update({
                "ai_flags": battle.ai_flags,
                "trainer_class": battle.trainer_class,
                "trainer_name": battle.trainer_name,
                "lose_text": tuple(battle.lose_text),
                "shift": battle.shift})

    def factory(self):
        """A fresh battle at this start, as ``make(bag)`` first built it."""
        from .battle import TrainerBattle, WildBattle, trainer_party
        from .rng import Rng
        rng = Rng(self.rng_seed)
        player = copy.deepcopy(self.player)
        bag = dict(self.bag)
        if self.wild:
            return WildBattle(player, copy.deepcopy(self.enemy[0]), bag, rng,
                              **self.kwargs)
        party = trainer_party(self.trainer["name"], self.trainer["female"],
                              self.trainer["party"], rng)
        return TrainerBattle(
            player, party, self.trainer["ai_flags"], bag, rng,
            trainer_class=self.trainer["trainer_class"],
            trainer_name=self.trainer["trainer_name"],
            lose_text=self.trainer["lose_text"], items=self.trainer["items"],
            shift=self.trainer["shift"], **self.kwargs)
